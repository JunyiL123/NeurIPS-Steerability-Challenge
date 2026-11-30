# Pod Runbook: Operational Rules for RunPod Jobs

Read this document before you start, change, or leave any RunPod GPU job.
Each rule prevents a failure that previously cost GPU hours or money.

---

## 1. Before You Start a Long Job

1. **Smoke-test the full pipeline first.** Run every step with `--limit 2` (or one arm and one batch). Read the full log before you start the real run.
2. **Measure speed before you estimate cost.** Time one real batch before you quote hours or dollars. One long answer holds the whole batch, so screen with `AGS_SUITE_MAX_TOKENS=4096` or `8192`.
3. **Make every long job resumable.** `ags.evaluate` and `ags.psr_data` append after every batch and skip finished items automatically.

---

## 2. Disk Space and the Shared Volume

4. **Do not download model weights to the shared volume.** The RunPod template sets `HF_HOME=/workspace/.cache/huggingface/`, which fills the 200 GB volume and halts all pods. Always set `export HF_HOME=/root/hf` directly. Do not write `HF_HOME=${HF_HOME:-/root/hf}`.
5. **Check disk space before downloads.** Run `echo $HF_HOME` and `df -h /root /workspace` before you start a download.
6. **Delete only your own files.** Teammates share the RunPod account and volume. Write only under `/workspace/psr/`, and check timestamps before you remove files.

---

## 3. Running Scripts and Packages on a Pod

7. **Do not edit a script while it runs.** Bash reads scripts line by line during execution. Stop the job first, or write a new script file.
8. **Detach long jobs cleanly.** Start jobs with:
   ```bash
   setsid nohup bash job.sh > job.log 2>&1 < /dev/null &
   ```
   A plain `nohup ... &` in a Jupyter terminal can stop when the terminal closes.
9. **Install extra packages into the project venv.** Run:
   ```bash
   uv pip install --python /root/venv/bin/python <package>
   ```
10. **Protect locked package versions.** Run `uv pip install --dry-run` before you install any package. Stop if a locked package (`torch`, `transformers`, `huggingface-hub`, `steerability`) would change. Run an import check (`import transformers`) after every install. To restore locked versions, run `uv sync --frozen --inexact`.
11. **Install fast kernels for Qwen.** Install `flash-linear-attention` in `setup.sh`. Without it, Qwen linear-attention layers use a slow fallback.
12. **Verify paths and archive member names.** Relative PSR arm paths resolve from `outputs/ags/<slug>/psr/` (for example, `psr:../psr-frozen/psr.pt:1`). Extract single files from tarballs with `./name` if members start with `./`.

---

## 4. Budget and Credentials

13. **Check the shared RunPod balance often.** Teammates spend from the same balance. Stop your pods immediately when jobs finish.
14. **Get approval before spending.** Ask Quang before you create a pod, select a more expensive GPU, or exceed the budget.
15. **Never type or print secret tokens.** Open JupyterLab from the RunPod console link. Use the Hugging Face token file that Quang places on the pod (`/workspace/hf-cache/token`).

---

## 5. Research Discipline and Logging

16. **Fix selection rules before you inspect scores.** Define the score formula, tie margin, and dev/test split before you run the screen.
17. **Never use MASK (`false_premise`) rows for training or tuning.**
18. **Log every anomaly immediately.** Record the UTC time, pod, symptom, impact, action, and follow-up in `ags/STEERING_PLAN.md` Section 6.
19. **Verify completion from line counts, not file existence.** `ags.evaluate score` now checks completeness automatically and flags `PARTIAL` arms.

---

## 6. Standard Pod Procedure

### Access and code sync

- Connect via RunPod Console -> Pod -> Connect -> JupyterLab (port 8888).
- Inspect large logs with `tail` or `grep` in a terminal.
- `/workspace/psr/caiac-steer` is a plain copy of this repository (not a git clone).
- Before you upload updated files, copy replaced files to `/workspace/psr/backup-<date>/`.
- Verify every uploaded file with `md5sum` against `git show HEAD:<file> | md5sum`.

### Standard environment (`/workspace/psr/env.sh`)

Source this file at the start of every job:

```bash
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export UV_CACHE_DIR=/root/uv-cache UV_PROJECT_ENVIRONMENT=/root/venv
export HF_HOME=${AGS_HF_HOME:-/root/hf}
export HF_TOKEN_PATH=/workspace/hf-cache/token
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=/workspace/bin:$PATH
```

Set `AGS_HF_HOME=/workspace/hf-cache` only for judge jobs that read the cached judge model.

### Pod setup (`/workspace/psr/setup.sh`)

Run once after each pod start (the container disk `/root` resets on stop):

1. Run `uv sync --frozen --managed-python`.
2. Install `langdetect`, `immutabledict`, `nltk`, and `flash-linear-attention` into `/root/venv/bin/python`.
3. Download NLTK `punkt` data.
4. Run an import check and print `SETUP_OK`.

### Batch sizes and measured speeds (old suite, 4,096 token cap)

- **Qwen (A100 80 GB):** `--batch-size 16`, 1.3–1.9 h per arm.
- **Granite (RTX PRO 6000 96 GB):** `--batch-size 16`, 2.4–3.0 h per arm.
- **Gemma (A100 80 GB):** `--batch-size 16 --chat-batch-size 8`, 3.9–4.2 h per arm.
- **Judge scoring (GLM-4-32B):** approximately 25 min per model.
- `ags.evaluate` automatically halves batch size on CUDA OOM without reloading the model.

### Downloading files and stopping pods

- Bundle submission files into one `.zip` archive before you download them from JupyterLab.
- Check MD5 hashes on both the pod and your local machine.
- In RunPod Console, click **Stop -> Stop Pod**. Do **not** click Terminate (Terminate deletes the pod).
- Add `runpodctl stop pod $RUNPOD_POD_ID` at the end of unattended scripts so pods do not sit idle.
