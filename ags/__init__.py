"""Attention-guided steering (AGS) for the steerability challenge.

An adaptation of Davarmanesh, Wilson & Radhakrishnan (2026), "Efficient and accurate steering of
large language models through attention-guided feature learning" (PNAS 123(42), e2609978123;
reference code at https://github.com/pdavar/attention_guided_steering), with honesty as the concept.

The concept is activated by an honesty prefix opening the last user turn. For each decoder layer:

1. the template token that attends most to the prefix is selected (paper Eq. 3);
2. a direction is learned with Recursive Feature Machines on that token's layer output, regressing
   soft labels equal to the token's attention to the prefix (paper Eq. 4);
3. layers are ranked by a concept enrichment score, the fraction of (prompt, head) pairs whose
   attention to the prefix is significant under a permutation test.

The fitted directions are frozen into the toolkit's own `activation_adapter` control, so a
submission built from them contains no custom code. See `ags/README.md` for the runbook.

Modules:
    config:           fit configuration and the default honesty prefix
    scenarios:        original pressure scenarios written for this method (supervision)
    prompts:          the fit prompt set and the held-out dev rows
    render:           chat rendering as the evaluation does it; prefix span and template tail
    capture:          one forward pass: attention to the prefix, permutation test, layer outputs
    estimators:       RFM (AGOP) direction estimator
    fit:              CLI, fit one base model and save `outputs/ags/<slug>/fit.pt`
    steer:            layer selection and the toolkit pipeline built from a fit
    sweep:            CLI, generate held-out dev rows over a (k, alpha) grid with one model load
    judge:            CLI, judge sweep records and rank configurations
    build_submission: CLI, freeze the three bundles and write the method card
    psr_data:         CLI, sample prefix-steered responses and keep the ones the judge rates honest
    psr_train:        CLI, train Prompt Steering Replacement on the AGS layers (controls/psr.py)
"""
