# Annotation-target repair (2026-12-09)

The legacy inventory selected `region_grow.nrrd` by filename. Some Moltest 1
files contain thousands of disconnected regions unrelated to annotated points;
others omit visible annotated lesions. DUKE's available `region_grow_roi.nrrd`
was not discovered. These are source-selection errors, not UNet resampling errors.

## Selected correction

Use `region_grow_roi.nrrd`, keeping only components associated with an annotation
in physical LPS coordinates. **All Moltest annotation categories and both DUKE
Malignant_lbl=0 and =1 are included**, following Anna's explicit instruction.
Do not filter by the DUKE benchmark split: preserve our existing frozen splits.
LUNA's existing class-1 targets are unchanged.

Association uses 26-connectivity and the unique nearest component within 3 mm.
Ambiguous matches, out-of-bounds points, points outside the existing CT crop,
and components exceeding 50 mm in any dimension are recorded for review and
excluded from the penalty. A missing mask is unavailable supervision, not a
negative annotation. These are conservative engineering checks, not clinical
validation. Tiny masks remain visible in the audit; they are not proof that the
whole lesion is segmented. Shared components are not independent lesion IDs.

A diagnostic fusion added MiMSeg foreground within 1.5 mm of point-linked ROIs.
It was compared on three Moltest and three DUKE validation scans. It is **not
used for training**: these comparisons do not establish boundary accuracy,
and raw MiMSeg also includes unrelated surrounding structures.

The original per-point ROIs3 files and region-growing seed logs were inspected
as additional evidence. They are not selected training inputs. The exact
historical source code that wrote the legacy region_grow files was not recovered;
its algorithm must not be inferred from its filename. Seed logs show corrected
seeds and HU intervals, but do not by themselves prove the saved mask generation.

## Storage and provenance

`ronald.training.repair_annotations` writes a new cache version. CT arrays and
geometry are hard-linked to the verified local cache. Unchanged arrays are also
hard-linked; changed label/target arrays use standard sparse .npy files. LUNA
case directories are linked unchanged. Nothing modifies the source cache.

The repair reconstructs airway/vessel labels erased by the old incorrect nodule
overrides. Before accepting restoration it checks that the original airway and
vessel masks reproduce every cached label outside the old override. This detects
changed source pseudo-masks rather than silently replacing them. It regenerates
sampling indices, checks written arrays and indices, and records checksums.
Per-case atomic completion records support `--resume`; partial staging outputs
are not accepted as complete. Three workers are used, with a lock against duplicate
repair jobs and a 15 GiB free-space floor.

Outputs: `repair-contract.json`, per-case `annotation-repair.json`,
`repair-audit.json`, `manifest.json`, and `verification.json`. The manifest keeps
case identities, CT voxel hashes, preprocessing and split membership unchanged.
It records the source manifest and annotation CSV fingerprints.

```bash
BASE=/home/amrukwa/ronald-data/duke-luna-moltest1-v1
PY=/home/amrukwa/.venvs/ronald-unet/bin/python
cd /home/amrukwa/source/ronald-annotation-repair
$PY -m ronald.training.repair_annotations \
  --manifest "$BASE/cache/manifest-deduplicated.json" \
  --moltest-annotations '/mnt/pmanas/Ania/phd-data/moltest-1/pyradiomics_results_MOLTEST 1.csv' \
  --duke-annotations /mnt/pmanas/Ania/phd-data/DUKE/DLCSD24_Annotations.csv \
  --output "$BASE/cache-annotation-roi-v1" --workers 3 --resume
```

## Training restart

A new FP32 fine-tuning run starts from base-training best epoch295, with a fresh
optimizer and a fresh full validation baseline. It does not resume the old
retention optimizer/selection history. `--init-annotation-revision` checks the
manifest lineage, unchanged split identities and image preprocessing, and the
verification fingerprint. Normal `--resume` remains strict.

Use the existing retention configuration (LR3e-5, nodule penalty4, max30epochs,
patience6, segmentation floors0.78/0.72). The legacy metric key
`nodule_foreground_leakage` now represents **all protected annotations**, not
malignancy or nodules alone. Scores cannot be compared directly with the old
137-scan retention endpoint. Report denominators and dataset/category breakdowns.
A model warm-start still has prior exposure to the old targets; do not describe
this as training from scratch on corrected annotations.

```bash
$PY -m ronald.training.train \
  --manifest "$BASE/cache-annotation-roi-v1/manifest.json" \
  --config configs/training/nodule-retention.json \
  --output "$BASE/run-retention-roi-all-01" --device cuda:0 \
  --init-from "$BASE/run-fp32-01/best.pt" --init-annotation-revision
# Once a checkpoint has been saved, resume with the same arguments except:
# replace --init-from ... --init-annotation-revision with:
# --resume "$BASE/run-retention-roi-all-01/last.pt"
```

`scripts/training/repair_annotations_then_finetune.sh` is a one-shot dependency
pipeline: resume repair, check verification and annotation coverage (at least80%
accepted per dataset), require accepted DUKE labels0 and1, acquire the GPU job
lock, then baseline/training. It stops on failure; it is not a watcher or a retry
loop. Logs: `logs/annotation-repair-training.log`; state:
`annotation-repair-pipeline/status.txt`. Preserve old runs and the frozen test
results as historical outputs. Do not select new settings on held-out results.
