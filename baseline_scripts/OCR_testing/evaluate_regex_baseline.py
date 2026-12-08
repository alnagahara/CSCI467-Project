from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

from train_ocr_baseline import (
    ADDRESS_RE,
    CATEGORY_LABELS,
    DOCUMENT_RE,
    EMAIL_RE,
    PHONE_RE,
    load_split,
)


def matches(category: str, text: str) -> bool:
    if category == "location":
        return bool(ADDRESS_RE.search(text))
    if category == "contact":
        return bool(EMAIL_RE.search(text) or PHONE_RE.search(text))
    if category == "identity_document":
        return bool(DOCUMENT_RE.search(text))
    raise ValueError(f"Unknown category: {category}")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    texts, _, labels, image_ids, failed = load_split(root, "val")
    categories = list(CATEGORY_LABELS)
    output = root / "outputs" / "ocr_regex"
    output.mkdir(parents=True, exist_ok=True)

    predictions = [{"image_id": image_id, "ocr_status": "error" if was_error else "ok"}
                   for image_id, was_error in zip(image_ids, failed)]
    rows = []
    for j, category in enumerate(categories):
        true = labels[:, j]
        pred = np.fromiter((int(matches(category, t)) for t in texts), dtype=np.int8,
                           count=len(texts))
        cm = confusion_matrix(true, pred, labels=[0, 1])
        report = {
            "category": category,
            "precision": float(precision_score(true, pred, zero_division=0)),
            "recall": float(recall_score(true, pred, zero_division=0)),
            "f1": float(f1_score(true, pred, zero_division=0)),
            "average_precision": float(average_precision_score(true, pred)),
            "confusion_matrix_0_1": cm.tolist(),
        }
        rows.append(report)
        for i, record in enumerate(predictions):
            record[f"{category}_true"] = int(true[i])
            record[f"{category}_pred"] = int(pred[i])
        print(f"{category}: F1={report['f1']:.4f} "
              f"precision={report['precision']:.4f} "
              f"recall={report['recall']:.4f} AP={report['average_precision']:.4f}")

    summary = {
        "method": "Fixed EasyOCR regex/keyword baseline (no learning)",
        "note": "Rules were imported unchanged from train_ocr_baseline.py; "
                "no thresholds or patterns were chosen using validation labels. "
                "AP for binary predictions is a coarse two-level ranking score.",
        "validation_examples": len(image_ids),
        "validation_ocr_errors": int(failed.sum()),
        "validation_macro_f1": float(np.mean([r["f1"] for r in rows])),
        "validation_macro_ap": float(np.mean([r["average_precision"] for r in rows])),
        "per_category": rows,
    }
    with (output / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    with (output / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(f"Macro-F1={summary['validation_macro_f1']:.4f} "
          f"Macro-AP={summary['validation_macro_ap']:.4f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
