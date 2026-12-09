#!/usr/bin/env bash
# One-shot repair -> verification -> GPU training, not a watcher/retry loop.
set -Eeuo pipefail
BASE=${BASE:-/home/amrukwa/ronald-data/duke-luna-moltest1-v1}
PYTHON=${PYTHON:-/home/amrukwa/.venvs/ronald-unet/bin/python}
REPO=${REPO:-/home/amrukwa/source/ronald-annotation-repair}
export PYTHONUTF8=1
mkdir -p "$BASE/logs" "$BASE/annotation-repair-pipeline"
STATE="$BASE/annotation-repair-pipeline/status.txt"
exec 8>"$BASE/annotation-repair-pipeline/launch.lock"
flock -n 8 || { echo 'Annotation repair pipeline already running'; exit 1; }
trap 'rc=$?; echo "FAILED exit=$rc line=$LINENO $(date -Iseconds)" > "$STATE"; exit "$rc"' ERR
cd "$REPO"
echo "repairing $(date -Iseconds)" > "$STATE"
"$PYTHON" -u -m ronald.training.repair_annotations \
  --manifest "$BASE/cache/manifest-deduplicated.json" \
  --moltest-annotations '/mnt/pmanas/Ania/phd-data/moltest-1/pyradiomics_results_MOLTEST 1.csv' \
  --duke-annotations '/mnt/pmanas/Ania/phd-data/DUKE/DLCSD24_Annotations.csv' \
  --output "$BASE/cache-annotation-roi-v1" --workers 3 --resume
"$PYTHON" - "$BASE" <<'PY'
import json,sys
from pathlib import Path
b=Path(sys.argv[1]);v=json.loads((b/'cache-annotation-roi-v1/verification.json').read_text())
assert v['status']=='passed',v
for ds in ('Moltest 1','DUKE'):
    statuses=v['by_dataset'][ds];total=sum(statuses.values())
    assert statuses.get('accepted',0)>0,ds
    assert statuses.get('accepted',0)/total>=.8,(ds,'More than 20% unresolved annotations: review before training',statuses)
audit=json.loads((b/'cache-annotation-roi-v1/repair-audit.json').read_text())
assert any(a['dataset']=='DUKE' and any(r.get('malignant_label')=='0' and r['status']=='accepted' for r in a['annotations']) for a in audit)
assert any(a['dataset']=='DUKE' and any(r.get('malignant_label')=='1' and r['status']=='accepted' for r in a['annotations']) for a in audit)
print('Annotation verification and launch gates passed:',v,flush=True)
PY
echo "verified_waiting_for_gpu_lock $(date -Iseconds)" > "$STATE"
exec 9>"$BASE/pipeline.lock"
flock 9
RUN="$BASE/run-retention-roi-all-01"
echo "baseline_or_training $(date -Iseconds)" > "$STATE"
if [[ -f "$RUN/last.pt" ]]; then
  "$PYTHON" -u -m ronald.training.train \
    --manifest "$BASE/cache-annotation-roi-v1/manifest.json" \
    --config "$REPO/configs/training/nodule-retention.json" \
    --output "$RUN" --device cuda:0 --resume "$RUN/last.pt"
else
  "$PYTHON" -u -m ronald.training.train \
    --manifest "$BASE/cache-annotation-roi-v1/manifest.json" \
    --config "$REPO/configs/training/nodule-retention.json" \
    --output "$RUN" --device cuda:0 \
    --init-from "$BASE/run-fp32-01/best.pt" --init-annotation-revision
fi
echo "completed $(date -Iseconds)" > "$STATE"
