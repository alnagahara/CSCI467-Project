# CSCI 467 reproducibility checklist

The assignment asks for the code that produced the reported results, created datasets (or links to third-party datasets), and **commands to generate the results**. Follow the concrete commands in [`README.md`](README.md). Check every final-report table/figure against them before submitting. This checklist reflects **files actually present** in this repository ZIP, not a claim that compute-heavy runs have been repeated.

## Included in this repository (confirmed)

- [x] Stage 1 OCR extraction, OCR comparison and CER/WER scoring scripts; regex, OCR logistic regression, CLIP and CLIP+OCR logistic regression scripts; MLP training script.
- [x] Stage 2 rule-based, structured/caption-only Qwen, automated-context, and exposure-aware policy scripts, plus policy-file JSON.
- [x] **Original OCR ground-truth file:** `outputs/ocr_engine_pilot_v1/ocr_accuracy_ground_truth.csv` — 20 rows (15 text, 3 no-text, 2 unreadable).
- [x] **All nine original MLP sweep JSONs:** `outputs/mlp_sweep/*.json`; summary CSV at `outputs/mlp_sweep_summary.csv`. The README now provides all nine command configurations and a safe place to save rerun metrics.
- [x] **Original 40-image/120-scenario policy annotations:** `outputs/policy_eval_v1/caption_policy_annotations.csv` (the accompanying derived-dev40 copy has identical bytes).
- [x] Project-created reviewed 160-image development expansion and corrected 200-image development annotations (480 and 600 scenarios respectively).
- [x] Separate 50-image/150-scenario **held-out annotations**; this is **not** evidence of completed held-out inference.
- [x] Saved corrected 200-image exposure-aware development predictions and error rows: `outputs/policy_eval_dev200/v2_aligned_no_stage1_fixed/`.
- [x] Source code, unit tests, developer-metric checker, and figure-generation script.
- [x] Original VISPR **dataset link** in README; original VISPR photos/annotation archives are not redistributed.
- [x] Documented run commands for Stage 1 training, all nine MLP sweep configurations, OCR scoring, Stage 2 development methods, saved metric verification, and future held-out evaluation.

## Outputs absent from this ZIP / conditional on reported experiments

- [ ] **OCR accuracy reproduction:** `outputs/ocr_engine_pilot_v1/{easyocr,tesseract,paddle}.csv` and the original 160-image `sample_manifest.csv` are not committed. The retained manual transcription CSV alone is insufficient to independently recompute historical CER/WER. The README documents regeneration and ID validation.
- [ ] **Stage 1 exact run artifacts:** extracted VISPR images/annotations, CLIP/OCR features and manifests, model weights, selected thresholds and per-image predictions are not committed. The README provides commands to regenerate them from the upstream dataset. If the report lists exact Stage 1 scores, archive metrics/configuration and verify regeneration.
- [ ] **Preliminary Stage 2 comparisons:** the original rule-based, structured and caption-only Qwen prediction/metric files are not committed. Code and rerun commands are present. Preserve result directories if the final report quotes them.
- [ ] **Held-out evaluation:** `outputs/policy_eval_heldout50/caption_policy_annotations.csv` is present, but the 50-image held-out model predictions and metrics are not. Do not state a held-out performance result until the corresponding inference has been completed and saved.
- [ ] **Environment provenance:** record the actual Python/CUDA/hardware versions, pinned packages (or `pip freeze`) and Ollama/Qwen model build/digest; `requirements.txt` is not a frozen environment manifest.
- [ ] **Final report:** include the actual public/private repository URL in the write-up, and confirm the report's eight required sections, 5–6 pages excluding references, comparison to midterm methods/baselines, and manual error analysis of the final model.

## Submission checks

1. Compare every reported table, number and plot against the saved output or the exact runnable command in the README. Keep **development** and **held-out** evaluations separate.
2. For OCR evaluation, match engine outputs to the **20 original annotated image IDs**; never regenerate/overwrite the ground-truth CSV using `prepare`.
3. For MLP reruns, save each run under a unique name; the trainer reuses `outputs/clip_ocr_mlp/` for model files.
4. Run `python -m unittest discover -s baseline_scripts/policy_testing -p 'test_*.py' -v` to check local policy tests. This does not validate neural-network reproducibility.
5. Review all custom annotations and output predictions for private information before publishing. Keep VISPR image archives outside the Git repository; cite/link the upstream source.

**Status summary:** The three previously missing source artifacts (OCR ground truth, 40-image policy annotations, and nine sweep JSON files) are **resolved**. The remaining checkboxes identify genuine data/runtime dependencies or experiment outputs that are not included here.