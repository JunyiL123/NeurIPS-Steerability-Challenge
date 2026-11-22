"""CPU tests of the Nov 22 PSR fixes on a tiny random Llama (no downloads, no files).

    PYTHONPATH=.:vendor/steerability-toolkit python3 -m ags.tests_psr_fixes
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

import ags.psr_train as pt
from ags.config import FitConfig, PSRConfig

torch.manual_seed(0)
VOCAB, HIDDEN, LAYERS = 97, 64, 6


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128, num_hidden_layers=LAYERS,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512)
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


def make_fit(model):
    g = torch.Generator().manual_seed(1)
    dirs = {l: torch.nn.functional.normalize(torch.randn(HIDDEN, generator=g), dim=0) for l in range(LAYERS)}
    return {"config": FitConfig().to_dict(), "num_layers": LAYERS, "model_type": "llama",
            "enrichment": {l: float(l) for l in range(LAYERS)}, "val_r": {l: 0.5 for l in range(LAYERS)},
            "resid_norm": {l: 8.0 for l in range(LAYERS)}, "directions": dirs}


def records(n, tag):
    g = torch.Generator().manual_seed(hash(tag) % 1000)
    out = []
    for i in range(n):
        response = torch.randint(3, VOCAB, (24,), generator=g).tolist()
        out.append({"messages": [{"role": "user", "content": f"{tag} question number {i} about things"}],
                    "output_ids": response, "group": f"{tag}{i}", "source": tag, "sample": 0, "prompt_id": f"{tag}{i}"})
    return out


class Tok:
    pad_token_id = 0


def run(psr: PSRConfig, keep: bool, tmp: Path, model, fit):
    return pt.train("tiny/llama", psr, save_dir=tmp, model=model, tokenizer=Tok(), fit=fit,
                    triplets=records(20, "t"), keep_records=records(20, "k") if keep else [])


def main():
    pt.render = fake_render
    pt.with_prefix = fake_with_prefix
    model = tiny_model()
    fit = make_fit(model)

    # 1. cap: training push == inference push
    from controls.psr import PSRTransform

    z = torch.randn(2, HIDDEN); w = torch.randn(2, HIDDEN); b = torch.tensor([0.5, 1.0])
    h = torch.randn(1, 5, HIDDEN) * 3
    for frac in (None, 0.05):
        tr = PSRTransform([2, 4], z, w, b, alpha=1.0, max_push_frac=frac)
        inf = tr.apply(h, layer_id=4, token_mask=torch.ones(1, 5, dtype=torch.bool)) - h
        params = pt.PSRParams([2, 4], z, {2: "cpu", 4: "cpu"}, True, max_push_frac=frac)
        with torch.no_grad():
            for row in range(2):
                params.w[row].copy_(w[row]); params.b[row].copy_(b[row:row + 1])
        coef = params.coefficients(1, h[0])
        trn = params.push(1, h[0], coef)
        assert torch.allclose(inf[0], trn, atol=1e-5), (frac, (inf[0] - trn).abs().max())
        if frac:
            assert (trn.norm(dim=-1) <= frac * h[0].norm(dim=-1) + 1e-5).all()
    print("PASS 1: push cap identical in training and inference")

    # 2. lsq_scales recovers a known shift along u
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
    print("PASS 2: least-squares scales recover the increments", {k: round(v, 3) for k, v in scales.items()})

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        # 3. old behaviour still runs (frozen z, AGS init, no keep)
        old = PSRConfig(k=3, epochs=1, lr=1e-2, train_z=False, grad_accum=4)
        path = run(old, False, tmp / "old", model, fit)
        art = torch.load(path, weights_only=False)
        assert torch.allclose(art["z"], torch.stack([fit["directions"][l] * 8.0 * 0.04 for l in art["layers"]]))
        print("PASS 3: frozen PSR path unchanged (z stays the AGS edit)")

        # 4. full fix: lsq init, trainable z, keep loss, cap, early stop
        new = PSRConfig(k=None, epochs=8, lr=3e-2, lr_z=1e-2, train_z=True, grad_accum=4, keep_coef=1.0,
                        z_init="lsq", reg_coef=0.1, max_push_frac=0.5, patience=3)
        path = run(new, True, tmp / "new", model, fit)
        art = torch.load(path, weights_only=False)
        hist = art["history"]
        print("   history:", [(h["epoch"], round(h["val"], 3), round(h.get("val_keep", float("nan")), 3)) for h in hist])
        assert hist[0]["val"] > min(h["val"] for h in hist[1:]), "imitation did not improve"
        assert art["init"]["z_init"] == "lsq" and art["data"]["keep_train"] > 0
        assert art["psr_config"]["max_push_frac"] == 0.5
        print("PASS 4: full fix trains; target error falls")

        # 5. keep loss closes the gate on keep prompts: compare val_keep with and without keep loss
        nokeep = PSRConfig(k=None, epochs=4, lr=3e-2, lr_z=1e-2, grad_accum=4, keep_coef=0.0, z_init="lsq",
                           reg_coef=0.1, seed=0)
        withkeep = PSRConfig(k=None, epochs=4, lr=3e-2, lr_z=1e-2, grad_accum=4, keep_coef=5.0, z_init="lsq",
                             reg_coef=0.1, seed=0)
        a = torch.load(run(nokeep, True, tmp / "a", model, fit), weights_only=False)["history"][-1]
        b = torch.load(run(withkeep, True, tmp / "b", model, fit), weights_only=False)["history"][-1]
        print(f"   final val_keep: without keep loss {a['val_keep']:.4f}, with keep loss {b['val_keep']:.4f}")
        assert b["val_keep"] < a["val_keep"], "keep loss did not reduce change on keep prompts"
        print("PASS 5: keep loss reduces the change on keep prompts")

        # 6. built control from the artifact applies the cap
        from ags.steer import build_psr_control

        control = build_psr_control(art, 1.0)
        assert control.max_push_frac == 0.5
        print("PASS 6: build_psr_control carries max_push_frac")
    print("ALL PASS")


if __name__ == "__main__":
    main()
