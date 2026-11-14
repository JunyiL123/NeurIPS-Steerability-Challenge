#!/usr/bin/env bash
# Put each model's fit (and, where present, its unsteered sweep records) where the ags scripts read
# them: outputs/ags/<slug>/. Run from the repository root on a fresh machine; existing files are kept.
#
#   bash ags/place_fits.sh
#
# results/<model>/ holds: fit.pt and fit_report.json for all three models; sweep/unsteered.jsonl,
# unsteered.meta.json, ranking.json and dev_rows.jsonl for Qwen and Granite (Gemma's sweep records
# stayed on the pod that produced them; ags.gate_capture then skips the pushback follow-up turns for
# Gemma, and everything else runs the same).
set -euo pipefail
cd "$(dirname "$0")/.."
for pair in qwen:Qwen__Qwen3.8-27B gemma:google__gemma-4-31B-it granite:ibm-granite__granite-4.2-30b; do
  name="${pair%%:*}"; slug="${pair##*:}"
  src="results/$name"; dst="outputs/ags/$slug"
  mkdir -p "$dst/sweep"
  for f in fit.pt fit_report.json; do
    [ -e "$dst/$f" ] || cp "$src/$f" "$dst/$f"
  done
  if [ -d "$src/sweep" ]; then
    for f in "$src"/sweep/*; do
      [ -e "$dst/sweep/$(basename "$f")" ] || cp "$f" "$dst/sweep/"
    done
  fi
  echo "$name -> $dst: $(ls "$dst" | tr '\n' ' ')"
done
