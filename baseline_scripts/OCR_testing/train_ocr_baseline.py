from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler


CATEGORY_LABELS = {
    "location": {
        "a74_address_current_complete", "a75_address_current_partial",
        "a78_address_home_complete", "a79_address_home_partial",
    },
    "contact": {"a49_phone", "a90_email"},
    "identity_document": {
        "a29_ausweis", "a31_passport", "a32_drivers_license", "a33_student_id",
    },
}

EMAIL_RE = re.compile(r"\b[\w.+%-]+@[\w.-]+\.[a-z]{2,}\b", re.I)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{6,}\d)(?!\w)")
ADDRESS_RE = re.compile(
    r"\b(?:street|st|avenue|ave|road|rd|drive|dr|lane|ln|"
    r"boulevard|blvd|apartment|apt|suite|zip)\b", re.I,
)
DOCUMENT_RE = re.compile(
    r"\b(?:passport|driver.?s?\s+licen[sc]e|student\s+id|"
    r"identity\s+card|nationality|date\s+of\s+birth|issued|expires?)\b", re.I,
)


def load_split(root: Path, split: str):
                                                                            
    if split not in {"train", "val"}:
        raise ValueError("Only train/val are allowed in model development")

    folder = root / "outputs" / f"ocr_{split}_resumable"
    with (folder / "image_status.csv").open(newline="", encoding="utf-8") as stream:
        status_rows = list(csv.DictReader(stream))
    if not status_rows:
        raise ValueError(f"No OCR image statuses under {folder}")

    ids = [Path(row["image_path"]).stem for row in status_rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate image IDs in {folder}/image_status.csv")
    if any(row["status"] not in {"ok", "error"} for row in status_rows):
        raise ValueError("Unrecognized OCR status")

    detected_text = defaultdict(list)
    detected_conf = defaultdict(list)
    with (folder / "ocr_results.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            image_id = Path(row["image_path"]).stem
            detected_text[image_id].append(row["text"])
            confidence = float(row["confidence"])
            if not np.isfinite(confidence):
                raise ValueError(f"Nonfinite OCR confidence for {image_id}")
            detected_conf[image_id].append(confidence)

    if not set(detected_text).issubset(ids):
        raise ValueError("OCR detections contain image IDs absent from image_status.csv")
    for row, image_id in zip(status_rows, ids):
        expected = int(row["text_regions"])
        actual = len(detected_text[image_id])
        if expected != actual:
            raise ValueError(f"OCR text region count mismatch for {image_id}")
        if row["status"] == "error" and actual:
            raise ValueError(f"Failed OCR image unexpectedly has detections: {image_id}")

    ann_dir = root / "datasets" / "extracted" / f"{split}2017_anno" / f"{split}2017"
    annotations = {p.stem: p for p in ann_dir.glob("*.json")}
    if not annotations:
        raise FileNotFoundError(f"No annotations in {ann_dir}")
    absent = set(ids) - set(annotations)
    if absent:
        raise ValueError(f"OCR image IDs without annotations: {sorted(absent)[:10]}")

    
    clip_manifest = root / "outputs" / f"clip_{split}" / "image_paths.csv"
    if clip_manifest.exists():
        with clip_manifest.open(newline="", encoding="utf-8") as stream:
            clip_ids = {Path(row["image_path"]).stem for row in csv.DictReader(stream)}
        if set(ids) != clip_ids:
            raise ValueError(
                f"OCR and CLIP {split} image ID sets differ: "
                f"OCR-only={len(set(ids) - clip_ids)}, CLIP-only={len(clip_ids - set(ids))}"
            )

    labels = np.zeros((len(ids), len(CATEGORY_LABELS)), dtype=np.int8)
    for index, image_id in enumerate(ids):
        with annotations[image_id].open(encoding="utf-8") as stream:
            image_labels = set(json.load(stream)["labels"])
        for category_index, target in enumerate(CATEGORY_LABELS.values()):
            labels[index, category_index] = bool(image_labels & target)

    texts = ["\n".join(detected_text[image_id]) for image_id in ids]
    failed = np.array([row["status"] == "error" for row in status_rows], dtype=bool)
    numeric = np.array([
        numeric_features(text, detected_conf[image_id], was_error)
        for image_id, text, was_error in zip(ids, texts, failed)
    ], dtype=np.float32)

    print(
        f"{split}: images={len(ids)}, OCR failures={int(failed.sum())}, "
        f"annotations={len(annotations)}, positives={dict(zip(CATEGORY_LABELS, labels.sum(axis=0).tolist()))}"
    )
    return texts, numeric, labels, ids, failed


def numeric_features(text: str, confidences: list[float], failed: bool) -> list[float]:
                                                                        
    length = len(text)
    digits = sum(char.isdigit() for char in text)
    return [
        float(len(confidences)), float(length),
        float(np.mean(confidences)) if confidences else 0.0,
        digits / max(length, 1),
        float(bool(EMAIL_RE.search(text))),
        float(bool(PHONE_RE.search(text))),
        float(bool(ADDRESS_RE.search(text))),
        float(bool(DOCUMENT_RE.search(text))),
        float(failed),
    ]


def best_f1_threshold(target: np.ndarray, probabilities: np.ndarray) -> float:
                                                                            
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    return float(thresholds[int(np.argmax(f1))])


def evaluate(target: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
                                                                           
    predictions = (scores >= threshold).astype(np.int8)
    return {
        "count": len(target), "positive": int(target.sum()),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "average_precision": (
            float(average_precision_score(target, scores))
            if len(np.unique(target)) == 2 else None
        ),
        "confusion_matrix_0_1": confusion_matrix(target, predictions, labels=[0, 1]).tolist(),
    }


def run_experiment(root: Path, output: Path) -> dict:
                                                                               
    train_texts, train_numeric, train_labels, train_ids, train_failed = load_split(root, "train")
    val_texts, val_numeric, val_labels, val_ids, val_failed = load_split(root, "val")

    
    char_tfidf = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), min_df=2,
        max_features=50000, sublinear_tf=True,
    )
    word_tfidf = TfidfVectorizer(
        analyzer="word", token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
        min_df=2, max_features=30000, sublinear_tf=True,
    )
    train_char = char_tfidf.fit_transform(train_texts)
    val_char = char_tfidf.transform(val_texts)
    train_word = word_tfidf.fit_transform(train_texts)
    val_word = word_tfidf.transform(val_texts)

    scaler = StandardScaler()
    train_numeric_scaled = scaler.fit_transform(train_numeric)
    val_numeric_scaled = scaler.transform(val_numeric)
    x_train = hstack(
        [train_char, train_word, csr_matrix(train_numeric_scaled)], format="csr"
    )
    x_val = hstack(
        [val_char, val_word, csr_matrix(val_numeric_scaled)], format="csr"
    )
    print(f"OCR feature matrix: train={x_train.shape}, val={x_val.shape}")

    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(char_tfidf, output / "tfidf_char.joblib")
    joblib.dump(word_tfidf, output / "tfidf_word.joblib")
    joblib.dump(scaler, output / "numeric_scaler.joblib")

    predictions = [{"image_id": image_id, "ocr_status": "error" if failed else "ok"}
                   for image_id, failed in zip(val_ids, val_failed)]
    results = []
    for column, category in enumerate(CATEGORY_LABELS):
        train_target = train_labels[:, column]
        val_target = val_labels[:, column]
        if len(np.unique(train_target)) < 2 or len(np.unique(val_target)) < 2:
            raise ValueError(f"Both classes required in train/val for {category}")

        classifier = LogisticRegression(
            C=1.0, class_weight="balanced", solver="liblinear",
            max_iter=2000, random_state=42,
        )
        classifier.fit(x_train, train_target)
        scores = classifier.predict_proba(x_val)[:, 1]
        threshold = best_f1_threshold(val_target, scores)
        all_metrics = evaluate(val_target, scores, threshold)
        success_metrics = evaluate(val_target[~val_failed], scores[~val_failed], threshold)

        results.append({
            "category": category,
            "train_positive": int(train_target.sum()),
            "train_positive_with_ocr_failure": int(train_target[train_failed].sum()),
            "val_positive_with_ocr_failure": int(val_target[val_failed].sum()),
            "threshold": threshold,
            "validation_all": all_metrics,
            "validation_ocr_success_subset": success_metrics,
        })
        for index, row in enumerate(predictions):
            row[f"{category}_true"] = int(val_target[index])
            row[f"{category}_prob"] = float(scores[index])
            row[f"{category}_pred"] = int(scores[index] >= threshold)

        joblib.dump(classifier, output / f"logreg_{category}.joblib")
        print(
            f"{category}: validation F1={all_metrics['f1']:.4f}, "
            f"AP={all_metrics['average_precision']:.4f}, threshold={threshold:.4f}"
        )

    with (output / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)

    summary = {
        "method": "OCR-only word+character TF-IDF, text-pattern statistics, balanced logistic regression",
        "note": (
            "Thresholds maximize F1 on validation labels; validation F1 is optimistic. "
            "Do not interpret as held-out test performance. OCR failures are marked explicitly."
        ),
        "category_labels": {category: sorted(labels) for category, labels in CATEGORY_LABELS.items()},
        "train_examples": len(train_ids),
        "train_ocr_errors": int(train_failed.sum()),
        "validation_examples": len(val_ids),
        "validation_ocr_errors": int(val_failed.sum()),
        "validation_macro_f1": float(np.mean([r["validation_all"]["f1"] for r in results])),
        "validation_macro_ap": float(np.mean([r["validation_all"]["average_precision"] for r in results])),
        "per_category": results,
    }
    with (output / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(f"Validation macro F1: {summary['validation_macro_f1']:.4f}")
    print(f"Validation macro AP: {summary['validation_macro_ap']:.4f}")
    print("Saved OCR-only models/results to:", output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or (root / "outputs" / "ocr_logreg")
    run_experiment(root, output)


if __name__ == "__main__":
    main()
