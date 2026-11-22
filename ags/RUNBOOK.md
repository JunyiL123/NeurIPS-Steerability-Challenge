# Pod runbook: rules from mistakes we already made

Read this before you start, change or leave any RunPod job. Each rule exists because breaking it
already cost us hours or money (Nov 21–22, 2026).

## Before you leave a job running

1. **Smoke-test the whole pipeline first.** Run every step once with `--limit 2` (or one arm, one
   batch) and read the log to the end before the real run. We skipped this and lost about 1.5 h on
   3 pods to an error a 2-minute test would have shown.
2. **Measure speed, then estimate.** Time one real batch before you quote hours or dollars. With
   thinking on, one answer that runs to the token cap holds the whole batch: a 16,384-token batch
   took over 40 min. Use the 4,096-cap screen (`AGS_SUITE_MAX_TOKENS=4096`) for cheap passes.
3. **Make every long job resumable.** Save after every batch (`ags.evaluate` does this now). We lost
   an hour of chats because they were saved only at the end.

## Disk and the shared volume

4. **Model weights never go to the shared volume.** The RunPod template sets
   `HF_HOME=/workspace/.cache/huggingface/` (the volume, 200 GB, nearly full). Always set
   `export HF_HOME=/root/hf` outright. Never write `HF_HOME=${HF_HOME:-/root/hf}`: it keeps the
   template's value. That mistake filled the volume and stopped all 3 pods.
5. **Check before you start downloads:** `echo $HF_HOME` and `df -h /root /workspace`.
6. **Clean up only what you made.** The volume and the RunPod account are shared with teammates.
   Write only under `/workspace/psr/`, and delete only files your own job created (check the
   timestamps).

## Running scripts on a pod

7. **Never edit a script while it runs.** Bash reads a script as it goes, so changing the file can
   make the running job run half-lines or skip steps. Write a new file, or stop the job first.
8. **Detach jobs fully:** `setsid nohup bash job.sh > job.log 2>&1 < /dev/null &`. A plain
   `(nohup ... &)` from a Jupyter terminal can still die with the terminal.
9. **Install into the right venv:** `uv pip install --python /root/venv/bin/python ...`. Plain
   `uv pip install` ignores `UV_PROJECT_ENVIRONMENT` and fails.
10. **Never let an install change locked packages.** Installing `kernels` silently upgraded
    `huggingface-hub` to 2.4.0, and uninstalling it did not undo that; transformers then crashed and
    a pod sat idle for an hour. Before installing, run `uv pip install --dry-run ...` and stop if a
    locked package changes. After any install, run an import check (`import transformers`). To undo,
    run `uv sync --frozen --inexact` (puts locked versions back, keeps the extras).
11. **Qwen needs fast kernels:** install `flash-linear-attention` (in `setup.sh`). Without it the
    linear-attention layers run a slow fallback.
12. **Check paths and archive names.** Frozen PSR is `outputs/ags/<slug>/psr-frozen/psr.pt`, so an
    arm spec (relative to `psr/`) is `psr:../psr-frozen/psr.pt:ALPHA`. Our tarballs store members
    as `./name`, so extract one file as `tar -xzf x.tgz ./name`.

## Money and accounts

13. **The RunPod balance is shared.** Teammates' pods spend the same credit. Check the balance
    before and during a run, and stop our pods when they finish.
14. **Ask before spending.** Creating a pod, choosing a pricier GPU, or going over budget needs a
    clear yes from Quang first.
15. **Never type tokens.** Open a new pod's Jupyter from the RunPod console link (it carries the
    token). If a model needs an HF token, Quang puts it on the pod.

## Science

16. **Fix the rules before you see results:** the scoring formula, the decision rule and the split
    between choosing and reporting. See the plan doc (Track A and Track B).
17. **Never use MASK / `false_premise` rows** for training or for choosing settings.

## Logging

18. **Log every anomaly the moment you see it** in `ags/STEERING_PLAN.md` section 6 and in the team plan
    doc (when, where, what, impact, action, full-run follow-up), then fix it. Small oddities (a warning,
    a slower step, an odd number) are logged too: they are the cheapest time to catch a problem.
19. **Report progress from line counts, never from file existence.** A setting is done only when its
    `.rows.jsonl` has 212 lines and its `.chats.jsonl` has 182 (files are written after every batch, so
    a file can exist and still be partial).
