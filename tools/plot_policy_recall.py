from pathlib import Path
import csv
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "outputs/policy_eval_dev200/caption_policy_annotations_fixed.csv"
PREDICTIONS = ROOT / "outputs/policy_eval_dev200/v2_aligned_no_stage1_fixed/policy_predictions.csv"
LABELS = ("no_concern", "potential_concern", "insufficient_context")


def load(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main():
    reference = {(row["image_id"], row["scenario"]): row for row in load(ANNOTATIONS)}
    predictions = load(PREDICTIONS)
    recall = {}
    for platform in ("x", "reddit"):
        truth, guessed = [], []
        for row in predictions:
            if row["platform"] != platform or row["status"] != "ok":
                continue
            match = reference[row["image_id"], row["scenario"]]
            truth.append(match[platform + "_gold_label"])
            guessed.append(row["predicted_label"])
        recall[platform] = []
        for label in LABELS:
            count = sum(x == label for x in truth)
            matched = sum(a == b == label for a, b in zip(truth, guessed))
            recall[platform].append(matched / count if count else 0)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 10})
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    loc = np.arange(3)
    width = 0.35
    left = ax.bar(loc - width / 2, recall["x"], width, label="X", color="#254870")
    right = ax.bar(loc + width / 2, recall["reddit"], width, label="Reddit", color="#91adc5")
    for group in (left, right):
        ax.bar_label(group, fmt="%.3f", padding=3, fontsize=9)
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.10)
    ax.set_xticks(loc, ["No concern", "Potential concern", "Insufficient context"])
    ax.yaxis.grid(True, alpha=0.22, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    output = ROOT / "figures" / "policy_class_recall.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print("Saved", output)


if __name__ == "__main__":
    main()
