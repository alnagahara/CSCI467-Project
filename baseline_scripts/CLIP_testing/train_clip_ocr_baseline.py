from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score


def import_ocr_baseline(root: Path):
                                                                               
    ocr_dir = root / "baseline_scripts" / "OCR_testing"
    if not (ocr_dir / "train_ocr_baseline.py").is_file():
        raise FileNotFoundError(
            f"Missing {ocr_dir / 'train_ocr_baseline.py'}; "
            "place the OCR training script there first."
        )
    sys.path.insert(0, str(ocr_dir))
    import train_ocr_baseline  

    return train_ocr_baseline


def load_clip(root: Path, split: str, expected_ids: list[str]) -> np.ndarray:
                                                                             
    folder = root / "outputs" / f"clip_{split}"
    with (folder / "image_paths.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = [Path(row["image_path"]).stem for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate CLIP image IDs in {folder / 'image_paths.csv'}")
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError(f"Duplicate OCR image IDs for {split}")
    if set(ids) != set(expected_ids):
        raise ValueError(
            f"{split} CLIP/OCR image IDs differ: "
            f"CLIP-only={sorted(set(ids) - set(expected_ids))[:5]}, "
            f"OCR-only={sorted(set(expected_ids) - set(ids))[:5]}"
        )

    features = np.load(folder / "features.npy", allow_pickle=False)
    if features.ndim != 2 or features.shape != (len(ids), 512):
        raise ValueError(
            f"Expected CLIP matrix {(len(ids), 512)} for {split}; got {features.shape}"
        )
    if not np.isfinite(features).all():
        raise ValueError(f"Nonfinite CLIP features for {split}")

    index = {image_id: row for row, image_id in enumerate(ids)}
    aligned = np.asarray(features[[index[image_id] for image_id in expected_ids]], dtype=np.float32)
    norm = np.linalg.norm(aligned, axis=1)
    if np.any(norm <= 1e-10):
        raise ValueError(f"Zero-norm CLIP embedding in {split}")
    return aligned / norm[:, None]


def transform_ocr(root: Path, train_texts, val_texts, train_numeric, val_numeric):
                                                                            
    ocr_models = root / "outputs" / "ocr_logreg"
    char = joblib.load(ocr_models / "tfidf_char.joblib")
    word = joblib.load(ocr_models / "tfidf_word.joblib")
    scaler = joblib.load(ocr_models / "numeric_scaler.joblib")
    return (
        (char.transform(train_texts), word.transform(train_texts), scaler.transform(train_numeric)),
        (char.transform(val_texts), word.transform(val_texts), scaler.transform(val_numeric)),
    )


def join_features(clip, ocr_features, clip_weight: float, numeric_weight: float):
                                                                                  
    text_char, text_word, numeric = ocr_features
    if not (clip.shape[0] == text_char.shape[0] == text_word.shape[0] == numeric.shape[0]):
        raise ValueError("CLIP and OCR feature row counts do not match")
    if not np.isfinite(numeric).all():
        raise ValueError("Nonfinite OCR numeric features")
    return hstack(
        [csr_matrix(clip * clip_weight), text_char, text_word,
         csr_matrix(np.asarray(numeric, dtype=np.float32) * numeric_weight)],
        format="csr", dtype=np.float32,
    )


def load_reference_predictions(root: Path, name: str, val_ids: list[str], labels, categories):
                                                                                
    path = root / "outputs" / name / "validation_predictions.csv"
    if not path.exists():
        print(f"Reference {name}: missing {path}; skipping paired comparison")
        return None
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "image_id" not in rows[0]:
        print(f"Reference {name}: no image_id column; skipping")
        return None
    by_id = {row["image_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(val_ids):
        print(f"Reference {name}: validation image IDs differ; skipping")
        return None
    output = {}
    for column, category in enumerate(categories):
        try:
            targets = np.array([int(by_id[i][f"{category}_true"]) for i in val_ids])
            probabilities = np.array([float(by_id[i][f"{category}_prob"]) for i in val_ids])
            predictions = np.array([int(by_id[i][f"{category}_pred"]) for i in val_ids])
        except (KeyError, ValueError) as exc:
            print(f"Reference {name}: missing/incompatible {category} fields: {exc}; skipping")
            return None
        if not np.array_equal(targets, labels[:, column]):
            raise ValueError(f"Reference {name} ground-truth mismatch for {category}")
        if not np.isfinite(probabilities).all():
            raise ValueError(f"Nonfinite reference scores for {name}/{category}")
        output[category] = {"scores": probabilities, "predictions": predictions}
    return output


def run_experiment(root: Path, output: Path, clip_weight: float, numeric_weight: float):
                                                                                
    ocr = import_ocr_baseline(root)
    train_texts, train_numeric, train_labels, train_ids, train_failed = ocr.load_split(root, "train")
    val_texts, val_numeric, val_labels, val_ids, val_failed = ocr.load_split(root, "val")

    clip_train = load_clip(root, "train", train_ids)
    clip_val = load_clip(root, "val", val_ids)
    ocr_train, ocr_val = transform_ocr(
        root, train_texts, val_texts, train_numeric, val_numeric
    )
    x_train = join_features(clip_train, ocr_train, clip_weight, numeric_weight)
    x_val = join_features(clip_val, ocr_val, clip_weight, numeric_weight)
    print(f"Fused matrices: train={x_train.shape}, val={x_val.shape}")

    categories = list(ocr.CATEGORY_LABELS)
    references = {
        "clip_only": load_reference_predictions(
            root, "clip_logreg", val_ids, val_labels, categories
        ),
        "ocr_only": load_reference_predictions(
            root, "ocr_logreg", val_ids, val_labels, categories
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    records = [
        {"image_id": image_id, "ocr_status": "error" if failed else "ok"}
        for image_id, failed in zip(val_ids, val_failed)
    ]
    per_category = []
    for column, category in enumerate(categories):
        y_train, y_val = train_labels[:, column], val_labels[:, column]
        if len(np.unique(y_train)) != 2 or len(np.unique(y_val)) != 2:
            raise ValueError(f"Both label classes are required for {category}")

        classifier = LogisticRegression(
            C=1.0, class_weight="balanced", solver="liblinear",
            max_iter=2000, random_state=42,
        )
        classifier.fit(x_train, y_train)
        scores = classifier.predict_proba(x_val)[:, 1]
        threshold = ocr.best_f1_threshold(y_val, scores)
        metrics = ocr.evaluate(y_val, scores, threshold)
        subset_metrics = ocr.evaluate(y_val[~val_failed], scores[~val_failed], threshold)

        comparisons = {}
        for baseline, reference in references.items():
            if reference is None:
                continue
            ref = reference[category]
            
            ref_ap = float(average_precision_score(y_val, ref["scores"]))
            ref_f1 = float(f1_score(y_val, ref["predictions"], zero_division=0))
            comparisons[baseline] = {
                "reference_validation_f1": ref_f1,
                "reference_validation_ap": ref_ap,
                "f1_delta_fusion_minus_reference": float(metrics["f1"] - ref_f1),
                "ap_delta_fusion_minus_reference": float(
                    metrics["average_precision"] - ref_ap
                ),
                "fusion_recovers_reference_false_negatives": int(
                    ((ref["predictions"] == 0) & (y_val == 1) & (scores >= threshold)).sum()
                ),
                "fusion_loses_reference_true_positives": int(
                    ((ref["predictions"] == 1) & (y_val == 1) & (scores < threshold)).sum()
                ),
            }
        for row, y, score in zip(records, y_val, scores):
            row[f"{category}_true"] = int(y)
            row[f"{category}_prob"] = float(score)
            row[f"{category}_pred"] = int(score >= threshold)

        joblib.dump(classifier, output / f"logreg_{category}.joblib")
        per_category.append({
            "category": category,
            "train_positive": int(y_train.sum()),
            "val_positive": int(y_val.sum()),
            "threshold": threshold,
            "validation_all": metrics,
            "validation_ocr_success_subset": subset_metrics,
            "comparisons": comparisons,
        })
        print(
            f"{category}: F1={metrics['f1']:.4f}, AP={metrics['average_precision']:.4f}, "
            f"threshold={threshold:.4f}"
        )
        for baseline, comparison in comparisons.items():
            print(
                f"  vs {baseline}: ΔF1={comparison['f1_delta_fusion_minus_reference']:+.4f}, "
                f"ΔAP={comparison['ap_delta_fusion_minus_reference']:+.4f}"
            )

    with (output / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "method": "Frozen CLIP ViT-B/32 + saved OCR TF-IDF/statistics + class-weighted logistic regression",
        "note": (
            "Validation thresholds are chosen to maximize F1 on the same validation set; "
        ),
        "clip_weight": clip_weight,
        "ocr_text_weight": 1.0,
        "ocr_numeric_weight": numeric_weight,
        "category_labels": {name: sorted(labels) for name, labels in ocr.CATEGORY_LABELS.items()},
        "train_examples": len(train_ids),
        "validation_examples": len(val_ids),
        "train_ocr_failures": int(train_failed.sum()),
        "validation_ocr_failures": int(val_failed.sum()),
        "feature_dimensions": int(x_train.shape[1]),
        "validation_macro_f1": float(np.mean([row["validation_all"]["f1"] for row in per_category])),
        "validation_macro_ap": float(np.mean([row["validation_all"]["average_precision"] for row in per_category])),
        "per_category": per_category,
    }
    with (output / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(f"Validation macro F1: {summary['validation_macro_f1']:.4f}")
    print(f"Validation macro AP: {summary['validation_macro_ap']:.4f}")
    print(f"Saved fused models and results to: {output}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--clip-weight", type=float, default=1.0)
    parser.add_argument("--numeric-weight", type=float, default=0.25)
    args = parser.parse_args()
    if not all(np.isfinite(x) and x > 0 for x in (args.clip_weight, args.numeric_weight)):
        parser.error("--clip-weight and --numeric-weight must be positive finite numbers")
    root = args.root.resolve()
    output = args.output or root / "outputs" / "clip_ocr_logreg"
    run_experiment(root, output, args.clip_weight, args.numeric_weight)


if __name__ == "__main__":
    main()
