# Detecting Privacy Risks in Social Media Images

This repository contains the **Stage 1 image-privacy classifiers** (OCR, CLIP, logistic-regression and MLP baselines) and **Stage 2 X/Reddit policy-assessment methods** (rules, structured/caption-only Qwen, automatic context extraction, and an exposure-aware model). It includes the project's annotated policy-evaluation CSVs, the original 20-image OCR transcription annotations, all nine saved MLP hyperparameter-sweep metrics, and saved development policy predictions/errors.

**Evaluation scope:** The committed exposure-aware policy predictions are for a **200-image development set** (600 scenarios, two platform labels per scenario). The 50-image held-out dataset is included as annotations, **not** as completed held-out model predictions or metrics. Do not report a development number as a held-out result.

## Setup and external data

Run the examples below from the repository root. Python **3.10+** is needed for the source syntax; exact tested package versions have not been recovered. Use a virtual environment and record versions for new runs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional, preferably in a separate environment for PaddleOCR:
# python -m pip install -r requirements-ocr-optional.txt
# Install the Tesseract executable separately (on Ubuntu: sudo apt install tesseract-ocr)
# For Stage 2, install and start Ollama separately:
ollama pull qwen3:8b
```

Download the **VISPR** image/annotation dataset from [the official VISPR project page](https://tribhuvanesh.github.io/vpa/). We do not redistribute VISPR images. Put its `.tar.gz` archives in `datasets/tars/`, then extract:

```bash
python baseline_scripts/extract_datasets.py
```

The Stage 1 commands below expect `datasets/extracted/train2017/train2017/`, `datasets/extracted/val2017/val2017/` and the corresponding `train2017_anno/train2017/`, `val2017_anno/val2017/` annotation directories. Check the extracted names before proceeding. Generated raw image features, model weights, temporary manifests and engine predictions are deliberately not committed; they must be regenerated on a machine with VISPR available.

## Stage 1 — OCR, CLIP and privacy classifiers

### A. OCR-engine comparison (160 validation images)

The benchmark script generates a fixed seeded sample manifest and records OCR extraction coverage and timing. Run each engine in an environment where it is installed. **`summary` does not measure recognition accuracy.**

```bash
python baseline_scripts/OCR_testing/benchmark_ocr_engines.py manifest --count 160 --per-category 25 --seed 467
for engine in easyocr tesseract paddle; do
  python baseline_scripts/OCR_testing/benchmark_ocr_engines.py run --engine "$engine"
done
python baseline_scripts/OCR_testing/benchmark_ocr_engines.py summary
```

A manifest is generated only if `outputs/ocr_engine_pilot_v1/sample_manifest.csv` is absent; the script intentionally refuses to overwrite an existing manifest. OCR predictions go into `outputs/ocr_engine_pilot_v1/{easyocr,tesseract,paddle}.csv`. These three **engine output CSVs are not in this repository**.

### B. OCR transcription accuracy (20 annotated images)

The **original, completed annotations** are included at `outputs/ocr_engine_pilot_v1/ocr_accuracy_ground_truth.csv`: 20 sampled images, of which 15 have transcribed text, 3 are marked `no_text`, and 2 are marked `unreadable`. **Do not run `ocr_accuracy_pilot.py prepare` in this repository**: that would attempt to create an annotation CSV that already exists and the script correctly refuses to overwrite it.

After generating the engine output CSVs from the **matching 160-image manifest**, confirm the image IDs in the committed ground truth are covered. The CSV's `image_path` values are from the original machine, so don't use them as paths on a different machine. The scoring code joins the annotations and engine outputs on `image_id`:

```bash
python - <<'PY'
import csv
from pathlib import Path
base = Path('outputs/ocr_engine_pilot_v1')
def ids(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return {row['image_id'] for row in csv.DictReader(f)}
reference = ids(base / 'ocr_accuracy_ground_truth.csv')
for engine in ('easyocr', 'tesseract', 'paddle'):
    missing = reference - ids(base / (engine + '.csv'))
    print(engine, 'missing annotated IDs:', len(missing), sorted(missing)[:5])
    if missing:
        raise SystemExit('OCR engine output is missing annotated IDs; use the corresponding sample/engine outputs.')
PY
python baseline_scripts/OCR_testing/ocr_accuracy_pilot.py score
```

The second command generates `ocr_accuracy_metrics.json` and `ocr_accuracy_per_image.csv`. Scoring requires matching original sample IDs; simply regenerating a different random sample would **not** reproduce the reported accuracy experiment. The original per-engine output CSVs and original 160-image manifest are not committed, so exact historical CER/WER values cannot be recomputed from the repository alone without re-extracting OCR on the matched annotated images.

### C. Extract OCR and CLIP features; train linear and MLP baselines

Run these before the Stage 1 classifiers and before any Stage 2 baseline that needs Stage 1 probabilities:

```bash
python baseline_scripts/OCR_testing/ocr_extract_resumable.py --input datasets/extracted/train2017/train2017 --output outputs/ocr_train_resumable --chunk-size 100
python baseline_scripts/OCR_testing/ocr_extract_resumable.py --input datasets/extracted/val2017/val2017 --output outputs/ocr_val_resumable --chunk-size 100
python baseline_scripts/CLIP_testing/clip_features.py --input datasets/extracted/train2017/train2017 --output outputs/clip_train --batch-size 8
python baseline_scripts/CLIP_testing/clip_features.py --input datasets/extracted/val2017/val2017 --output outputs/clip_val --batch-size 8

python baseline_scripts/OCR_testing/evaluate_regex_baseline.py
python baseline_scripts/OCR_testing/train_ocr_baseline.py
python baseline_scripts/CLIP_testing/train_clip_baseline.py
python baseline_scripts/CLIP_testing/train_clip_ocr_baseline.py
python baseline_scripts/CLIP_testing/train_privacy_mlps.py --epochs 20 --hidden 128 --dropout 0.25 --lr 0.001 --models image_only multimodal ocr_only
```

The MLP uses seed 467, batch size 256, AdamW with weight decay `1e-4`, 2 hidden layers (the second has half as many units), 2,048 selected OCR text features, and numeric OCR feature weight 0.25, unless changed on the command line. Its best epoch is selected using **validation macro AP** and validation F1 thresholds are also selected on validation data. The outputs go to `outputs/clip_mlp/`, `outputs/clip_ocr_mlp/`, and `outputs/ocr_mlp/`. They are development results, **not independent test results**.

### D. All nine MLP hyperparameter configurations

The nine **original metrics JSON files** are already included in `outputs/mlp_sweep/`, and `outputs/mlp_sweep_summary.csv` is a convenience summary. The commands below use the settings saved inside those JSONs: each run trains the **multimodal** MLP for up to 20 epochs with seed 467 and batch size 256. They save new rerun metrics to **`outputs/mlp_sweep_rerun/`** rather than replacing the committed original JSONs.

**Caution:** `train_privacy_mlps.py` writes to the same `outputs/clip_ocr_mlp/` directory on every run, overwriting its model and prediction files. The loop immediately copies each metrics JSON to its own rerun filename; preserve any earlier models/predictions you need before running it.

```bash
mkdir -p outputs/mlp_sweep_rerun
while read -r hidden dropout lr filename; do
  python baseline_scripts/CLIP_testing/train_privacy_mlps.py \
    --epochs 20 --batch-size 256 --seed 467 \
    --hidden "$hidden" --dropout "$dropout" --lr "$lr" --models multimodal
  cp outputs/clip_ocr_mlp/metrics.json "outputs/mlp_sweep_rerun/$filename"
done <<'CONFIGS'
128 0.25 0.001 h128_d0.25_lr0.001.json
192 0.25 0.001 h192_d0.25_lr0.001.json
256 0.10 0.001 h256_d0.10_lr0.001.json
256 0.25 0.0007 h256_d0.25_lr0.0007.json
256 0.25 0.001 h256_d0.25_lr0.001.json
256 0.25 0.0015 h256_d0.25_lr0.0015.json
256 0.40 0.001 h256_d0.40_lr0.001.json
384 0.25 0.001 h384_d0.25_lr0.001.json
512 0.25 0.001 h512_d0.25_lr0.001.json
CONFIGS
```

The saved highest **validation macro AP** belongs to `h512_d0.25_lr0.001.json` (approximately **0.619**). To leave the selected 512-unit model/predictions in `outputs/clip_ocr_mlp/` for Stage 2 integration, rerun it last if necessary:

```bash
python baseline_scripts/CLIP_testing/train_privacy_mlps.py --epochs 20 --hidden 512 --dropout 0.25 --lr 0.001 --models multimodal
```

A rerun can differ somewhat with hardware, libraries or model nondeterminism; the archived JSONs record the original development metrics, not proof of an independent reproduction.

## Stage 2 — X and Reddit policy assessment

Project-created annotated datasets are committed:

| Dataset | Location | Size |
|---|---|---|
| Original 40-image development set | `outputs/policy_eval_v1/caption_policy_annotations.csv` | 120 scenarios |
| 160-image development expansion | `outputs/policy_eval_dev160/reviewed_dev160.csv` | 480 scenarios |
| Combined, corrected 200-image development set | `outputs/policy_eval_dev200/caption_policy_annotations_fixed.csv` | 600 scenarios |
| Separate 50-image held-out annotations | `outputs/policy_eval_heldout50/caption_policy_annotations.csv` | 150 scenarios |

Each scenario is scored for **both X and Reddit**. Annotation data was manually reviewed; the preparation scripts produce sampling/annotation templates, not an automatic replacement for human-reviewed gold labels. The `dev40_derived_from_fixed_dev200.csv` is byte-identical to the original 40-image `caption_policy_annotations.csv` included in this archive.

### A. Preliminary 40-image baselines (requires Stage 1 validation predictions)

```bash
python baseline_scripts/policy_testing/run_policy_baseline.py \
  --annotations outputs/policy_eval_v1/caption_policy_annotations.csv \
  --stage1-predictions outputs/clip_ocr_mlp/validation_predictions.csv
python baseline_scripts/policy_testing/run_policy_llm.py \
  --annotations outputs/policy_eval_v1/caption_policy_annotations.csv \
  --stage1-predictions outputs/clip_ocr_mlp/validation_predictions.csv \
  --mode both --model qwen3:8b
```

Rule-based results are saved under `outputs/policy_pilot_v1/rule_baseline_clip_ocr_mlp/`. Structured and caption-only Qwen outputs each receive a separate model/mode directory under `outputs/policy_pilot_v1/`. These preliminary prediction files are **not included** in the ZIP and need their Stage 1 predictions plus Ollama for reruns.

### B. Final development methods (200-image dataset)

Launch the local Ollama service and make sure `qwen3:8b` is installed. Reproduce the development methods using separate output directories to avoid mixing model caches:

```bash
python baseline_scripts/policy_testing/run_exposure_aware_policy.py \
  --input outputs/policy_eval_dev200/caption_policy_annotations_fixed.csv \
  --output-dir outputs/policy_eval_dev200/v2_rerun \
  --policy-file baseline_scripts/policy_testing/platform_policies_midterm_aligned_v1.json \
  --context-mode auto --model qwen3:8b --limit 0 \
  --timeout 90 --retries 0 --max-output-tokens 320 --num-ctx 4096

python baseline_scripts/policy_testing/run_auto_context_policy.py \
  --input outputs/policy_eval_dev200/caption_policy_annotations_fixed.csv \
  --output-dir outputs/policy_eval_dev200/auto_context_rerun \
  --policy-file baseline_scripts/policy_testing/platform_policies_midterm_aligned_v1.json \
  --context-mode auto --model qwen3:8b --limit 0 \
  --timeout 300 --retries 2
```

**Saved result available without rerunning Ollama:**
`outputs/policy_eval_dev200/v2_aligned_no_stage1_fixed/policy_predictions.csv` and `policy_errors.csv` capture the corrected exposure-aware development run **without Stage 1 inputs**. The saved development metrics are:

| Platform | Accuracy | Macro F1 |
|---|---:|---:|
| X | 0.8233 | 0.5008 |
| Reddit | 0.8633 | 0.5002 |

Those numbers were calculated on 600 development scenarios per platform, **not held-out examples**. They can be checked and the saved per-class recall figure recreated without Ollama:

```bash
python tools/check_policy_metrics.py \
  --annotations outputs/policy_eval_dev200/caption_policy_annotations_fixed.csv \
  --predictions outputs/policy_eval_dev200/v2_aligned_no_stage1_fixed/policy_predictions.csv
python tools/plot_policy_recall.py
```

`policy_errors.csv` contains misclassified development examples for manual failure analysis. The optional `--stage1-csv` flag on either final policy method enables a Stage 1 evidence ablation, provided a matching per-image Stage 1 prediction CSV exists (for example from the Stage 1 pipeline above). If you report that ablation, record the exact input and output directory.

### C. Held-out evaluation (annotations included; results not included)

To run an **untuned**, final evaluation on the 50-image held-out set, substitute the held-out input and fresh output directory:

```bash
python baseline_scripts/policy_testing/run_exposure_aware_policy.py \
  --input outputs/policy_eval_heldout50/caption_policy_annotations.csv \
  --output-dir outputs/policy_eval_heldout50/exposure_aware_final \
  --policy-file baseline_scripts/policy_testing/platform_policies_midterm_aligned_v1.json \
  --context-mode auto --model qwen3:8b --limit 0 \
  --timeout 90 --retries 0 --max-output-tokens 320 --num-ctx 4096

python baseline_scripts/policy_testing/run_auto_context_policy.py \
  --input outputs/policy_eval_heldout50/caption_policy_annotations.csv \
  --output-dir outputs/policy_eval_heldout50/auto_context_final \
  --policy-file baseline_scripts/policy_testing/platform_policies_midterm_aligned_v1.json \
  --context-mode auto --model qwen3:8b --limit 0 \
  --timeout 300 --retries 2
```

No held-out predictions or held-out metrics are committed. Do **not** treat these commands as evidence that those experiments were run or results obtained. Freeze all selections before evaluating held-out labels.

## Tests, software environment, and reproducibility limits

```bash
python -m unittest discover -s baseline_scripts/policy_testing -p 'test_*.py' -v
python --version
python -m pip freeze > local_pip_freeze.txt
# If installed: ollama --version && ollama show qwen3:8b
# If using NVIDIA GPU: nvidia-smi
```

The unit tests are local/static; they do **not** retrain the models or contact Ollama. Preserve `local_pip_freeze.txt` and hardware/model information for the actual evaluation environment; this repository does **not** claim exact tested versions or the original Ollama model digest. `requirements.txt` lists dependencies but is not a pinned lockfile. Privacy annotations should be reviewed before public publication.

**Audit status:** Original OCR ground truth, the original 40-image policy annotations, and all nine hyperparameter JSONs are now included. Remaining historical artifacts are mainly large/generated Stage 1 intermediate files, the original OCR engine CSVs/manifest, preliminary Stage 2 outputs, and any completed 50-image held-out predictions/metrics. They are not silently reconstructed here. See [`REPRODUCIBILITY_CHECKLIST.md`](REPRODUCIBILITY_CHECKLIST.md).