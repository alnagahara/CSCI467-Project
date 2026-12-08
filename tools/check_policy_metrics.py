import argparse
import csv
from collections import Counter
from pathlib import Path

LABELS = ("no_concern", "potential_concern", "insufficient_context")


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def score(y_true, y_pred):
    correct = sum(a == b for a, b in zip(y_true, y_pred))
    scores = []
    for label in LABELS:
        tp = sum(a == b == label for a, b in zip(y_true, y_pred))
        fp = sum(a != label and b == label for a, b in zip(y_true, y_pred))
        fn = sum(a == label and b != label for a, b in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
    return correct / len(y_true), sum(scores) / len(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    reference = {(r["image_id"], r["scenario"]): r for r in load(args.annotations)}
    predictions = load(args.predictions)
    for platform in ("x", "reddit"):
        actual, predicted = [], []
        for row in predictions:
            if row["platform"] != platform or row["status"] != "ok":
                continue
            key = row["image_id"], row["scenario"]
            if key not in reference:
                raise ValueError(f"Missing reference annotation: {key}")
            actual.append(reference[key][f"{platform}_gold_label"])
            predicted.append(row["predicted_label"])
        if not actual:
            print(f"{platform}: no completed predictions")
            continue
        accuracy, macro_f1 = score(actual, predicted)
        print(f"{platform}: {len(actual)} predictions, accuracy={accuracy:.4f}, macro F1={macro_f1:.4f}")
        print("Reference labels:", dict(Counter(actual)))
        print("Predicted labels:", dict(Counter(predicted)))


if __name__ == "__main__":
    main()
