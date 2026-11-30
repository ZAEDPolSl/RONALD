#!/usr/bin/env bash
# One-shot handoff: wait for successful base completion, then initialize/resume.
set -Eeuo pipefail
BASE=${BASE:-/home/amrukwa/ronald-data/duke-luna-moltest1-v1}
REPO=${REPO:-/home/amrukwa/source/ronald-retention}
PY=${PY:-/home/amrukwa/.venvs/ronald-unet/bin/python}
RUN="$BASE/run-retention-01"
exec 8>"$BASE/retention-handoff.lock"
flock -n 8 || { echo 'Retention handoff already active'; exit 1; }
# Do not overlap with current training. Successful status is required as well.
exec 9>"$BASE/pipeline.lock"
flock 9
if ! grep -qx 'training_completed run-fp32-01' "$BASE/status.txt"; then
    echo 'Base training did not complete successfully; not starting fine-tuning'; exit 1
fi
cd "$REPO"
args=(--init-from "$BASE/run-fp32-01/best.pt")
if test -f "$RUN/last.pt"; then args=(--resume "$RUN/last.pt"); fi
"$PY" -u -m ronald.training.train --manifest "$BASE/cache/manifest-deduplicated.json" \
    --config configs/training/nodule-retention.json --output "$RUN" --device cuda:0 "${args[@]}"
