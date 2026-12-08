import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


CATEGORY_LABELS = {
    "location": {
        "a74_address_current_complete",
        "a75_address_current_partial",
        "a78_address_home_complete",
        "a79_address_home_partial",
    },
    "contact": {"a49_phone", "a90_email"},
    "identity_document": {
        "a29_ausweis",
        "a31_passport",
        "a32_drivers_license",
        "a33_student_id",
    },
}


def load_split(root: Path, split: str):
                                                                                 
    if split not in {"train", "val"}:
        raise ValueError("Only train and val are allowed for model selection")
    feature_dir = root / "outputs" / f"clip_{split}"
    X = np.load(feature_dir / "features.npy")
    if X.ndim != 2 or X.shape[1] != 512 or not np.isfinite(X).all():
        raise ValueError(f"Invalid CLIP features: {X.shape}")
    with (feature_dir / "image_paths.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(X):
        raise ValueError(f"Feature/CSV length mismatch: {len(X)} vs {len(rows)}")
    if any(int(row["row"]) != i for i, row in enumerate(rows)):
        raise ValueError("image_paths.csv rows aren't aligned with features.npy")

    ids = [Path(row["image_path"]).stem for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate image IDs detected in CLIP features")
    annotation_dir = root / "datasets" / "extracted" / f"{split}2017_anno" / f"{split}2017"
    annotations = {p.stem: p for p in annotation_dir.glob("*.json")}
    if not annotations:
        raise FileNotFoundError(f"No annotations in {annotation_dir}")
    unknown_ids = set(ids) - set(annotations)
    if unknown_ids:
        raise ValueError(f"CLIP IDs without annotations: {sorted(unknown_ids)[:10]}")

    y = np.zeros((len(ids), len(CATEGORY_LABELS)), dtype=np.int8)
    for i, image_id in enumerate(ids):
        with annotations[image_id].open(encoding="utf-8") as f:
            labels = set(json.load(f)["labels"])
        for j, relevant in enumerate(CATEGORY_LABELS.values()):
            y[i, j] = int(bool(labels.intersection(relevant)))

    missing = sorted(set(annotations) - set(ids))
    print(f"{split}: features={len(X)}, annotations={len(annotations)}, absent images={len(missing)}")
    if missing:
        print("  Missing IDs:", ", ".join(missing[:20]))
    print("  Positive labels:", dict(zip(CATEGORY_LABELS, y.sum(axis=0).tolist())))
    return X.astype(np.float32), y, ids


def best_f1_threshold(y_true, probabilities):
                                                            
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds):
        raise ValueError("No candidate thresholds")
    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    index = int(np.argmax(f1_values))
    return float(thresholds[index])


def run_experiment(root: Path, output: Path):
                                                                             
    X_train, y_train, train_ids = load_split(root, "train")
    X_val, y_val, val_ids = load_split(root, "val")
    output.mkdir(parents=True, exist_ok=True)

    results = []
    predictions = {}
    for col, category in enumerate(CATEGORY_LABELS):
        train_target = y_train[:, col]
        val_target = y_val[:, col]
        if len(np.unique(train_target)) != 2 or len(np.unique(val_target)) != 2:
            raise ValueError(f"Both classes are required for {category}")

        model = LogisticRegression(
            max_iter=4000, class_weight="balanced", C=1.0, random_state=42
        )
        model.fit(X_train, train_target)
        scores = model.predict_proba(X_val)[:, 1]
        threshold = best_f1_threshold(val_target, scores)
        predicted = (scores >= threshold).astype(np.int8)

        metrics = {
            "category": category,
            "train_positive": int(train_target.sum()),
            "val_positive": int(val_target.sum()),
            "threshold": threshold,
            "precision": float(precision_score(val_target, predicted, zero_division=0)),
            "recall": float(recall_score(val_target, predicted, zero_division=0)),
            "f1": float(f1_score(val_target, predicted, zero_division=0)),
            "average_precision": float(average_precision_score(val_target, scores)),
            "confusion_matrix_0_1": confusion_matrix(val_target, predicted, labels=[0, 1]).tolist(),
        }
        results.append(metrics)
        predictions[category] = (scores, predicted)
        joblib.dump(model, output / f"logreg_{category}.joblib")
        print(
            f"{category}: val F1={metrics['f1']:.4f}, "
            f"AP={metrics['average_precision']:.4f}, threshold={threshold:.4f}"
        )

    with (output / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["image_id"]
        for category in CATEGORY_LABELS:
            fieldnames += [f"{category}_true", f"{category}_prob", f"{category}_pred"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, image_id in enumerate(val_ids):
            row = {"image_id": image_id}
            for col, category in enumerate(CATEGORY_LABELS):
                scores, predicted = predictions[category]
                row[f"{category}_true"] = int(y_val[i, col])
                row[f"{category}_prob"] = float(scores[i])
                row[f"{category}_pred"] = int(predicted[i])
            writer.writerow(row)

    summary = {
        "method": "Frozen CLIP ViT-B/32 + class-weighted logistic regression",
        "note": "Validation F1 is threshold-optimized on the same validation set.",
        "category_labels": {k: sorted(v) for k, v in CATEGORY_LABELS.items()},
        "train_examples": len(train_ids),
        "validation_examples": len(val_ids),
        "validation_macro_f1": float(np.mean([r["f1"] for r in results])),
        "validation_macro_ap": float(np.mean([r["average_precision"] for r in results])),
        "per_category": results,
    }
    with (output / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Validation macro F1: {summary['validation_macro_f1']:.4f}")
    print(f"Validation macro AP: {summary['validation_macro_ap']:.4f}")
    print("Saved results to:", output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or (root / "outputs" / "clip_logreg")
    run_experiment(root, output)


if __name__ == "__main__":
    main()
