# Nodule-retention fine-tuning

Run only after the base run completes. Reuse the verified cache and frozen splits. FP32, learning rate3e-5, nodule CE weight4 (previously2); other loss/sampling settings unchanged. Up to30epochs, validation/checkpoint everyepoch, patience6validation checks. No test-set selection.

Initialize from the final base best.pt with --init-from (fresh optimizer/scheduler). Validation baseline runs first and is saved as best.pt/last.pt at epoch-1, so a worse fine-tuned model never replaces the baseline. Require airway Dice>=0.78 and vessel Dice>=0.72, then maximize1-minus scan-mean nodule foreground leakage, improvement>0.0001. Floors are initial experimental guardrails, not clinical acceptance thresholds. Missing validation nodules or a baseline below floors stops the run.

Component diagnostics use26-connected components of available region-grown masks, not verified lesion identities. Report each scan's minimum/mean component retention and fraction with>=95%voxels retained; summary is scan-averaged. Inspect per-case CSV for severe failures. Cached masks cannot establish retention outside annotated regions.

Server launcher (one-shot dependency wait, no periodic watcher):

```bash
BASE=/home/amrukwa/ronald-data/duke-luna-moltest1-v1
nohup bash /home/amrukwa/source/ronald-retention/scripts/training/finetune_after_base.sh > "$BASE/logs/retention-handoff.log" 2>&1 < /dev/null &
```

It waits for the existing pipeline lock, requires successful base completion, then uses the final best checkpoint. Re-running the launcher resumes fine-tuning's last.pt with unchanged settings. It refuses overlapping launchers; it does not retry failures or survive a server reboot automatically. Baseline failure before last.pt requires inspecting and moving aside the incomplete output directory before retrying.
