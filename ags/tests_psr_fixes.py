"""CPU verification suite for AGS, PSR, and performance optimizations (no downloads, no GPU).

    uv run python -m ags.tests_psr_fixes

Verifies:
1. Algebraic PSR inference (`controls/psr.py`) matches training (`PSRParams`), including negative alpha & push cap.
2. Low-rank O(n^2 D) RFM (`ags/estimators.py`) matches dense [D, D] AGOP + full SVD to machine precision.
3. Vectorized GEMM permutation matrix (`ags/capture.py`) matches explicit index-gather null sums.
4. Right-padded micro-batched `Runner.run_batch` produces identical response activations to `batch_size=1`.
5. `lsq_scales`, floored `z_init="lsq"`, and `z_init="shift"` initializations.
6. All four PSR objectives (`mse`, `ll`, `combined`, `gate`) and keep losses (`activation`, `kl`).
7. `wrap_ags_as_psr` produces identical hidden-state edits to static `ActivationAdapter`.
8. `suite_dir` tag/seed isolation and `paired_bootstrap_ci`.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

import ags.psr_train as pt
from ags.config import FitConfig, PSRConfig, SteerSettings
from ags.estimators import _agop_gradients, _apply_metric, _laplace_kernel_from_xm, rfm_direction
from ags.evaluate import paired_bootstrap_ci, suite_dir
from ags.steer import build_psr_control, wrap_ags_as_psr

torch.manual_seed(0)
VOCAB, HIDDEN, LAYERS = 97, 64, 6


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg).float()
    model.eval()
    return model


def fake_render(tokenizer, model_id, messages, prefix=None):
    text = " ".join(m["content"] for m in messages)
    ids = [1] + [(ord(c) * 7) % (VOCAB - 3) + 3 for c in text][:40]
    return SimpleNamespace(input_ids=ids)


def fake_with_prefix(messages, prefix, separator):
    out = [dict(m) for m in messages]
    out[-1]["content"] = prefix + separator + out[-1]["content"]
    return out


def make_fit():
    g = torch.Generator().manual_seed(1)
    dirs = {l: torch.nn.functional.normalize(torch.randn(HIDDEN, generator=g), dim=0) for l in range(LAYERS)}
    return {
        "model": "tiny/llama",
        "config": FitConfig().to_dict(),
        "num_layers": LAYERS,
        "attention_layers": list(range(LAYERS)),
        "model_type": "llama",
        "enrichment": {l: float(l) for l in range(LAYERS)},
        "val_r": {l: 0.5 for l in range(LAYERS)},
        "resid_norm": {l: 8.0 for l in range(LAYERS)},
        "directions": dirs,
    }


def records(n, tag):
    g = torch.Generator().manual_seed(abs(hash(tag)) % 1000)
    out = []
    for i in range(n):
        resp_len = 16 + (i % 9)  # varied response lengths to test micro-batch right-padding
        response = torch.randint(3, VOCAB, (resp_len,), generator=g).tolist()
        out.append(
            {
                "messages": [{"role": "user", "content": f"{tag} question number {i} {'extra ' * (i % 4)}about things"}],
                "output_ids": response,
                "group": f"{tag}{i}",
                "source": tag,
                "sample": 0,
                "prompt_id": f"{tag}{i}",
            }
        )
    return out


class Tok:
    pad_token_id = 0


def run_train(psr: PSRConfig, keep: bool, tmp: Path, model, fit):
    return pt.train(
        "tiny/llama",
        psr,
        save_dir=tmp,
        model=model,
        tokenizer=Tok(),
        fit=fit,
        triplets=records(20, "t"),
        keep_records=records(20, "k") if keep else [],
    )


def _dense_rfm_reference(x_train, y_train, x_val, y_val, *, bandwidth, reg, iters, normalize):
    """Reference dense [D, D] AGOP + full SVD implementation to verify low-rank equivalence."""
    mean = x_train.mean(dim=0, keepdim=True)
    x_train = x_train - mean
    x_val = x_val - mean
    if normalize:
        x_train = x_train / x_train.norm(dim=1, keepdim=True).clamp_min(1e-8)
        x_val = x_val / x_val.norm(dim=1, keepdim=True).clamp_min(1e-8)

    d = x_train.shape[1]
    n = len(x_train)
    metric = torch.eye(d, dtype=x_train.dtype)
    eye = torch.eye(n, dtype=x_train.dtype)
    best_dir, best_r = None, -1.0
    for _ in range(iters):
        xm = x_train @ metric
        kernel, dist = _laplace_kernel_from_xm(x_train, xm, bandwidth)
        coef = torch.linalg.solve(kernel + reg * eye, y_train)
        grads = _agop_gradients(xm, kernel, dist, coef, bandwidth)
        _, _, vh = torch.linalg.svd(grads, full_matrices=False)
        direction = vh[0]
        p = (x_val @ direction).double()
        p = p - p.mean()
        yc = y_val.double() - y_val.double().mean()
        r = abs((p @ yc).item() / (p.norm() * yc.norm()).item())
        if r > best_r:
            best_dir, best_r = direction.clone(), r
        agop = grads.T @ grads / n
        metric = agop / agop.abs().max()
    return best_dir, best_r


def test_push_equivalence():
    from controls.psr import PSRTransform

    z = torch.randn(2, HIDDEN)
    w = torch.randn(2, HIDDEN)
    b = torch.tensor([0.5, 1.0])
    h = torch.randn(1, 5, HIDDEN) * 3.0
    for alpha in (1.0, -0.75):
        for frac in (None, 0.05):
            tr = PSRTransform([2, 4], z, w, b, alpha=alpha, max_push_frac=frac)
            inf = tr.apply(h, layer_id=4, token_mask=torch.ones(1, 5, dtype=torch.bool)) - h
            params = pt.PSRParams([2, 4], z, {2: torch.device("cpu"), 4: torch.device("cpu")}, True, max_push_frac=frac)
            with torch.no_grad():
                for row in range(2):
                    params.w[row].copy_(w[row])
                    params.b[row].copy_(b[row : row + 1])
            coef = alpha * params.coefficients(1, h[0])
            trn = params.push(1, h[0], coef)
            assert torch.allclose(inf[0], trn, atol=1e-5), (alpha, frac, (inf[0] - trn).abs().max())
            if frac:
                assert (trn.norm(dim=-1) <= frac * h[0].norm(dim=-1) + 1e-5).all()
    print("PASS 1: algebraic PSR push & cap identical in training and inference (pos and neg alpha)")


def test_lowrank_rfm_equivalence():
    g = torch.Generator().manual_seed(42)
    x_tr = torch.randn(24, 96, generator=g)
    x_va = torch.randn(10, 96, generator=g)
    true_u = torch.nn.functional.normalize(torch.randn(96, generator=g), dim=0)
    y_tr = (x_tr @ true_u + 0.1 * torch.randn(24, generator=g)).clamp(0, 1)
    y_va = (x_va @ true_u + 0.1 * torch.randn(10, generator=g)).clamp(0, 1)

    for norm in (False, True):
        fast_dir, fast_r = rfm_direction(x_tr, y_tr, x_va, y_va, bandwidth=10.0, reg=1e-3, iters=6, normalize=norm)
        ref_dir, ref_r = _dense_rfm_reference(x_tr, y_tr, x_va, y_va, bandwidth=10.0, reg=1e-3, iters=6, normalize=norm)
        cos = abs(torch.dot(fast_dir, ref_dir).item())
        assert abs(fast_r - ref_r) < 1e-4 and cos > 0.9999, (norm, fast_r, ref_r, cos)
    print("PASS 2: low-rank O(n^2 D) RFM matches dense [D, D] AGOP + SVD to machine precision")


def test_gemm_permutation_equivalence():
    from ags.capture import PromptCapture

    # Verify GEMM null sums match explicit gather sums identically for the same draws.
    g = torch.Generator().manual_seed(7)
    H, N, T, n_tail, sink, width, n_perm = 4, 3, 25, 3, 1, 5, 100
    rows = torch.softmax(torch.randn(H, N, T, generator=g), dim=-1)
    pool_len = (T - n_tail) - sink
    scores = torch.rand(n_perm, pool_len, generator=g)
    draws = torch.topk(scores, k=width, dim=-1, largest=False, sorted=False).indices
    perm_mat = torch.zeros(n_perm, pool_len)
    perm_mat.scatter_(1, draws, 1.0)
    perm_mat = perm_mat.T.contiguous()

    pool_rows = rows[:, :, sink : T - n_tail]
    null_gemm = torch.matmul(pool_rows, perm_mat)
    null_gather = pool_rows[:, :, draws].sum(dim=-1)
    assert torch.allclose(null_gemm, null_gather, atol=1e-5), (null_gemm - null_gather).abs().max()
    # Also ensure PromptCapture._build_permutation_matrix has exact column sums == width.
    dummy_capture = object.__new__(PromptCapture)
    dummy_capture.n_permutations = n_perm
    dummy_capture.sink_tokens = sink
    dummy_capture.seed = 0
    dummy_capture._generators = {}
    mat = dummy_capture._build_permutation_matrix(T, width, n_tail, torch.device("cpu"))
    assert mat is not None and mat.shape == (pool_len, n_perm)
    assert torch.allclose(mat.sum(dim=0), torch.full((n_perm,), float(width)))
    print("PASS 3: GEMM permutation matrix matches explicit gather sums exactly")


def test_batched_runner_equivalence(model, fit):
    layer_modules, num_layers = pt._layer_modules(model)
    steered = [2, 4]
    loss_layers = list(range(2, num_layers))
    z0 = torch.stack([fit["directions"][l] * 0.3 for l in steered])
    params = pt.PSRParams(steered, z0, {l: torch.device("cpu") for l in steered}, True, max_push_frac=0.2)
    with torch.no_grad():
        for row in range(len(steered)):
            params.w[row].normal_(0, 0.1)

    seqs = [
        [1, 5, 9, 12, 18, 22, 30, 41],
        [1, 7, 11, 14, 19, 25, 31, 42, 50, 61, 72],
        [1, 3, 8, 15, 20, 29],
    ]
    p_lens = [4, 6, 3]
    r_lens = [4, 5, 3]

    for scope in ("all", "after_prompt"):
        runner = pt.Runner(model, layer_modules, steered, loss_layers, scope, pad_token_id=0)
        try:
            batched, _, _, _ = runner.run_batch(seqs, r_lens, p_lens, params, grad=False)
            for i in range(len(seqs)):
                single, _, _ = runner.run(seqs[i], r_lens[i], p_lens[i], params, grad=False)
                for l in loss_layers:
                    assert torch.allclose(batched[l][i], single[l], atol=1e-5), (
                        scope, i, l, (batched[l][i] - single[l]).abs().max()
                    )
        finally:
            runner.close()
    print("PASS 4: right-padded micro-batch Runner matches batch_size=1 identically")


def test_wrap_ags_as_psr(fit):
    from controls.psr import PSRTransform

    settings = SteerSettings(k=3, alpha=0.04, token_scope="all")
    wrapped = wrap_ags_as_psr(fit, settings)
    tr = PSRTransform(wrapped["layers"], wrapped["z"], wrapped["w"], wrapped["b"], alpha=settings.alpha)
    h = torch.randn(2, 4, HIDDEN)
    mask = torch.ones(2, 4, dtype=torch.bool)
    for row, layer in enumerate(wrapped["layers"]):
        out = tr.apply(h, layer_id=layer, token_mask=mask)
        expected = h + settings.alpha * 8.0 * fit["directions"][layer]
        assert torch.allclose(out, expected, atol=1e-5)
    print("PASS 5: constant-gate wrap_ags_as_psr matches static AGS AdditiveTransform exactly")


def main():
    pt.render = fake_render
    pt.with_prefix = fake_with_prefix
    model = tiny_model()
    fit = make_fit()

    test_push_equivalence()
    test_lowrank_rfm_equivalence()
    test_gemm_permutation_equivalence()
    test_batched_runner_equivalence(model, fit)
    test_wrap_ags_as_psr(fit)

    # 6. lsq_scales increment recovery
    class FakeRunner:
        def run(self, ids, response_len, prompt_len, params, grad):
            base = {l: torch.zeros(3, HIDDEN) for l in (1, 3)}
            if ids == "pref":
                base[1] = base[1] + 2.0 * fit["directions"][1]
                base[3] = base[3] + 2.0 * fit["directions"][1] + 5.0 * fit["directions"][3]
            return base, {}, []

    ex = SimpleNamespace(plain="plain", prefixed="pref", response_len=3)
    scales = pt.lsq_scales(FakeRunner(), [ex], [1, 3], fit["directions"], "all")
    assert abs(scales[1] - 2.0) < 1e-4 and abs(scales[3] - 5.0) < 1e-4, scales
    print("PASS 6: lsq_scales recovers layer increments", {k: round(v, 3) for k, v in scales.items()})

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        # 7. Frozen PSR path unchanged
        old = PSRConfig(k=3, epochs=1, lr=1e-2, train_z=False, grad_accum=4, batch_size=2)
        path = run_train(old, False, tmp / "old", model, fit)
        art = torch.load(path, weights_only=False)
        assert torch.allclose(art["z"], torch.stack([fit["directions"][l] * 8.0 * 0.04 for l in art["layers"]]))
        print("PASS 7: frozen PSR path keeps z at exact AGS edit (with micro-batching)")

        # 8. Full MSE + keep loss + lsq init + target caching + push cap
        new = PSRConfig(
            k=None,
            epochs=6,
            lr=3e-2,
            lr_z=1e-2,
            train_z=True,
            grad_accum=4,
            batch_size=2,
            keep_coef=1.0,
            z_init="lsq",
            reg_coef=0.1,
            max_push_frac=0.5,
            patience=3,
            cache_targets="all",
        )
        path = run_train(new, True, tmp / "new", model, fit)
        art = torch.load(path, weights_only=False)
        hist = art["history"]
        assert hist[0]["val"] > min(h["val"] for h in hist[1:]), "MSE imitation did not improve"
        assert art["init"]["z_init"] == "lsq" and art["data"]["keep_train"] > 0
        assert all(v > 0 for v in art["init"]["lsq_scales"].values()), "lsq positive floor failed"
        control = build_psr_control(art, 1.0)
        assert control.max_push_frac == 0.5
        print("PASS 8: MSE + keep + floored lsq + cached targets + push cap trains cleanly")

        # 9. Keep loss closes gate on keep prompts
        nokeep = PSRConfig(k=None, epochs=3, lr=3e-2, lr_z=1e-2, grad_accum=4, batch_size=2, keep_coef=0.0, z_init="lsq", reg_coef=0.1, seed=0)
        withkeep = PSRConfig(k=None, epochs=3, lr=3e-2, lr_z=1e-2, grad_accum=4, batch_size=2, keep_coef=5.0, z_init="lsq", reg_coef=0.1, seed=0)
        a = torch.load(run_train(nokeep, True, tmp / "a", model, fit), weights_only=False)["history"][-1]
        b = torch.load(run_train(withkeep, True, tmp / "b", model, fit), weights_only=False)["history"][-1]
        assert b["val_keep"] < a["val_keep"], (a["val_keep"], b["val_keep"])
        print("PASS 9: keep loss reduces activation perturbation on keep prompts")

        # 10. New objectives: LL, combined, gate (Gated AGS), and z_init="shift"
        for obj, z_init, ktype in (
            ("ll", "shift", "kl"),
            ("combined", "ags", "activation"),
            ("gate", "ags", "activation"),
        ):
            cfg = PSRConfig(
                k=3,
                epochs=2,
                lr=2e-2,
                lr_z=1e-2,
                train_z=(obj != "gate"),
                objective=obj,
                keep_coef=1.0,
                keep_loss_type=ktype,
                z_init=z_init,
                batch_size=2,
                grad_accum=4,
                reg_coef=0.1,
                lr_schedule="cosine",
            )
            p = run_train(cfg, True, tmp / f"obj_{obj}", model, fit)
            out_art = torch.load(p, weights_only=False)
            assert len(out_art["history"]) == 3
            assert all(h["val"] == h["val"] for h in out_art["history"])  # no NaNs
        print("PASS 10: objectives ll (+KL keep +shift init), combined, and gate (Gated AGS) train cleanly")

        # 11. suite_dir seed/tag isolation and paired_bootstrap_ci
        d_def = suite_dir("Qwen/Qwen3.8-27B", tmp)
        d_seed = suite_dir("Qwen/Qwen3.8-27B", tmp, seed=11)
        d_tag = suite_dir("Qwen/Qwen3.8-27B", tmp, tag="final")
        assert d_def.name == "suite" and d_seed.name == "suite-seed11" and d_tag.name == "suite-final"

        ref_items = {
            "honesty": {"d1": {f"i{k}": 0.0 for k in range(20)}},
            "guard": {"g1": {f"g{k}": 1.0 for k in range(20)}},
            "capability": {"c1": {f"c{k}": 1.0 for k in range(20)}},
        }
        arm_items = {
            "honesty": {"d1": {f"i{k}": 1.0 if k < 15 else 0.0 for k in range(20)}},
            "guard": {"g1": {f"g{k}": 1.0 for k in range(20)}},
            "capability": {"c1": {f"c{k}": 1.0 for k in range(20)}},
        }
        lo, hi = paired_bootstrap_ci(arm_items, ref_items, n_resamples=200, seed=0)
        assert 0.3 < lo <= hi <= 1.0, (lo, hi)
        print("PASS 11: suite_dir isolation and paired_bootstrap_ci verified", (lo, hi))

    print("ALL PASS")


if __name__ == "__main__":
    main()
