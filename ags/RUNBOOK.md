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

## How we operate the pods (what worked on Nov 21-22)

- **Access:** RunPod console -> pod -> Connect -> Jupyter Lab (port 8888; the link carries the token, never
  type it). Work in a JupyterLab terminal. Read long logs with `tail`/`grep`, not by opening files.
- **Code on the volume:** `/workspace/psr/caiac-steer` is a plain copy of this repo (NOT a git repo). To
  update it: back up the files you replace to `/workspace/psr/backup-<date>/`, upload the new files with
  JupyterLab's Upload button into the right folder (confirm "Overwrite"), then compare `md5sum` on the pod
  with `git show HEAD:<file> | md5sum` here. Never edit files while a job uses them (rule 7).
- **`/workspace/psr/env.sh`** (source it in every job):

      export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 UV_CACHE_DIR=/root/uv-cache UV_PROJECT_ENVIRONMENT=/root/venv
      export HF_HOME=${AGS_HF_HOME:-/root/hf} HF_TOKEN_PATH=/workspace/hf-cache/token
      export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=/workspace/bin:$PATH

  (`AGS_HF_HOME` is only for jobs that read the cached judge; model weights go to `/root/hf`, rule 4.)
- **`/workspace/psr/setup.sh`** (once per pod start; the container disk is wiped on stop):
  `uv sync --frozen --managed-python`, then `uv pip install --python /root/venv/bin/python` langdetect,
  immutabledict, nltk, flash-linear-attention; nltk punkt; ends with an import check printing `SETUP_OK`.
- **`/workspace/psr/screen.sh M B arms...`**: sets `AGS_SUITE_MAX_TOKENS=4096`, runs
  `python -m ags.evaluate generate --model M --batch-size B --arm ...` (halves the batch and retries on
  a failure such as CUDA OOM), then `HF_HOME=/workspace/hf-cache python -m ags.evaluate score --model M`
  (the GLM judge is cached there), and prints `SCREEN_DONE`. `refit_psr.sh` runs fit -> psr_prune ->
  psr_data generate -> judge -> psr_train and prints `REFIT_PSR_DONE`. Copy all of these into `ags/pod/`
  on the next run (E5 in NOV29_PLAN).
- **Batch sizes that worked:** Qwen 16 (A100), Granite 16 (RTX PRO 6000), Gemma 16 for rows but 8 for
  chats (16 ran out of memory on long answers).
- **Speeds at the 4,096 cap (one setting = 196 rows + 182 chats):** Qwen 1.3-1.9 h, Granite 2.4-3.0 h,
  Gemma 3.9-4.2 h at batch 8. Stronger steering gives longer answers and slower runs. Scoring: about 25 min.
- **Getting files off a pod:** zip them on the pod first (Chrome blocks several downloads from one page),
  download the zip once, check md5 on both sides.
- **Stopping:** RunPod console -> pod -> Stop -> Stop Pod. Never Terminate (it deletes the pod). Files on
  `/workspace` survive; the container disk (`/root`, model weights) does not. Stop each pod as soon as its
  last job and scoring end, and give long jobs a self-stop at the end (E3).
- **Check cadence that worked:** a check at each job's expected end plus every 90 min; the laptop must
  stay awake, or nothing can stop an idle pod (Nov 22: about $4 lost).

