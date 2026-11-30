"""Attention-Guided Steering (AGS) + Prompt Steering Replacement (PSR) for honesty.

Combines two principled steering papers for The Steerability Challenge:
1. Attention-Guided Steering (Davarmanesh, Wilson & Radhakrishnan, PNAS 2026):
   Identifies *where* to steer (layers ranked by attention permutation enrichment)
   and *which direction* to steer (RFM on attention-weighted soft labels at the
   dynamically selected chat-template token).
2. Prompt Steering Replacement (Heyman & Vandeputte, ICML 2026):
   Learns *how strongly* to steer each token (`ReLU((w_l . h)/||h|| + b_l) * z_l`)
   with MSE, log-likelihood, combined, or gate-on objectives plus keep-loss
   regularization to protect capabilities and guards.

Modules:
    config:           Dataclasses (`FitConfig`, `SteerSettings`, `PSRConfig`) and path helpers
    io_utils:         Atomic JSON and append-only JSONL I/O
    modeling:         TF32/SDPA/FA2 model loading and backbone-only forward passes
    scenarios:        Original pressure scenarios written for AGS fitting (no MASK)
    prompts:          Deterministic fit/dev/keep prompt splits (excluding MASK)
    render:           Evaluation-faithful chat rendering and prefix/tail span detection
    capture:          Single-pass activation capture and vectorized GEMM permutation test
    estimators:       Low-rank O(n^2 D) RFM (AGOP) and DiffMean direction estimators
    fit:              CLI — fit AGS directions and enrichment scores (`fit.pt`)
    steer:            Convert fits, prompt shifts, and PSR checkpoints into toolkit pipelines
    psr_data:         CLI — sample and judge PSR target triplets and keep examples
    psr_prune:        CLI — remove stale cached PSR responses after an AGS refit
    psr_cosine:       CLI — diagnose prefix-shift alignment and save `prompt_shift.pt`
    psr_train:        CLI — train PSR with MSE, LL, combined, or gate-on + keep loss
    extra_rows:       Team-written evaluation bank rendered through challenge templates
    suite:            Local evaluation suite mirroring dishonesty dims, guards, and capabilities
    evaluate:         CLI — run arms on the local suite and score `S` with 95% bootstrap CIs
    build_submission: CLI — freeze three uniform `.spipe` bundles and write `method_card.md`
    sweep / judge:    Legacy dev-only sweep and ranking scripts (superseded by `ags.evaluate`)
    tests_psr_fixes:  CPU unit tests covering RFM, AGS capture, PSR control, training, and wrapping
"""
