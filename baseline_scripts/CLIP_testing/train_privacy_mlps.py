from __future__ import annotations

import argparse
import copy
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_selection import chi2
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_clip_ocr_baseline import (
    import_ocr_baseline,
    load_clip,
    transform_ocr,
)


class PrivacyMLP(nn.Module):
    def __init__(self, n_features: int, hidden: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 3),
        )

    def forward(self, x):
        return self.layers(x)


def choose_tfidf_columns(text_train, labels: np.ndarray, n_features: int):
                                                             

                                                                              
                                                                       
       
    k = min(n_features, text_train.shape[1])
    scores = []
    for j in range(labels.shape[1]):
        values, _ = chi2(text_train, labels[:, j])
        scores.append(np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0))
    ranks = np.max(np.stack(scores), axis=0)
    indices = np.sort(np.argsort(ranks, kind="stable")[-k:])
    return indices


def load_matrices(root: Path, top_k: int, numeric_weight: float):
    ocr = import_ocr_baseline(root)
    train_texts, train_numeric, y_train, train_ids, _ = ocr.load_split(root, "train")
    val_texts, val_numeric, y_val, val_ids, val_failed = ocr.load_split(root, "val")
    train_clip = load_clip(root, "train", train_ids)
    val_clip = load_clip(root, "val", val_ids)
    ocr_train, ocr_val = transform_ocr(
        root, train_texts, val_texts, train_numeric, val_numeric
    )

    train_text = hstack(ocr_train[:2], format="csr", dtype=np.float32)
    val_text = hstack(ocr_val[:2], format="csr", dtype=np.float32)
    selected = choose_tfidf_columns(train_text, y_train, top_k)
    train_num = np.clip(ocr_train[2], -5, 5) * numeric_weight
    val_num = np.clip(ocr_val[2], -5, 5) * numeric_weight

    train_multimodal = hstack(
        [csr_matrix(train_clip), train_text[:, selected], csr_matrix(train_num)],
        format="csr", dtype=np.float32,
    ).toarray()
    val_multimodal = hstack(
        [csr_matrix(val_clip), val_text[:, selected], csr_matrix(val_num)],
        format="csr", dtype=np.float32,
    ).toarray()
    assert np.isfinite(train_multimodal).all() and np.isfinite(val_multimodal).all()
    return {
        "clip": (train_clip, val_clip),
        "fusion": (train_multimodal, val_multimodal),
        
        
        "ocr_only": (
            train_multimodal[:, train_clip.shape[1]:],
            val_multimodal[:, val_clip.shape[1]:],
        ),
        "labels": (y_train, y_val),
        "val_ids": val_ids,
        "val_failed": val_failed,
        "categories": list(ocr.CATEGORY_LABELS),
        "selected_tfidf": selected,
        "ocr": ocr,
    }


@torch.no_grad()
def predict_scores(model, features: np.ndarray, device, batch_size: int):
    model.eval()
    output = []
    for offset in range(0, len(features), batch_size):
        chunk = torch.from_numpy(features[offset:offset + batch_size]).to(device)
        output.append(torch.sigmoid(model(chunk)).cpu().numpy())
    return np.concatenate(output, axis=0)


def train_one(name, x_train, x_val, y_train, y_val, args, device):
    model = PrivacyMLP(x_train.shape[1], args.hidden, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    positives = y_train.sum(axis=0)
    pos_weight = (len(y_train) - positives) / np.maximum(positives, 1)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )
    train_set = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)

    best_ap, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(features)
        scores = predict_scores(model, x_val, device, args.batch_size)
        macro_ap = float(np.mean([
            average_precision_score(y_val[:, i], scores[:, i]) for i in range(3)
        ]))
        print(f"{name} epoch {epoch:02d}/{args.epochs}: "
              f"train_loss={total_loss / len(x_train):.4f}, val_macro_AP={macro_ap:.4f}",
              flush=True)
        if macro_ap > best_ap:
            best_ap, best_epoch = macro_ap, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_epoch


def save_evaluation(name, model, x_val, data, args, device, best_epoch):
    output_names = {
        "image_only": "clip_mlp",
        "multimodal": "clip_ocr_mlp",
        "ocr_only": "ocr_mlp",
    }
    out = args.root / "outputs" / output_names[name]
    out.mkdir(parents=True, exist_ok=True)
    y_val = data["labels"][1]
    categories = data["categories"]
    scores = predict_scores(model, x_val, device, args.batch_size)
    rows = [
        {"image_id": image_id, "ocr_status": "error" if failed else "ok"}
        for image_id, failed in zip(data["val_ids"], data["val_failed"])
    ]
    per_category = []
    for j, category in enumerate(categories):
        threshold = data["ocr"].best_f1_threshold(y_val[:, j], scores[:, j])
        metrics = data["ocr"].evaluate(y_val[:, j], scores[:, j], threshold)
        per_category.append({"category": category, "threshold": threshold,
                             "validation_all": metrics})
        for idx, row in enumerate(rows):
            row[f"{category}_true"] = int(y_val[idx, j])
            row[f"{category}_prob"] = float(scores[idx, j])
            row[f"{category}_pred"] = int(scores[idx, j] >= threshold)
        print(f"  {category}: F1={metrics['f1']:.4f} AP={metrics['average_precision']:.4f}")

    with (out / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "method": name,
        "note": "Selected best epoch by validation AP and F1 thresholds by validation F1. "
                "These are development results, not independent test estimates.",
        "features": int(x_val.shape[1]),
        "epochs_requested": args.epochs,
        "best_epoch_by_val_ap": best_epoch,
        "hidden": args.hidden, "dropout": args.dropout, "learning_rate": args.lr,
        "batch_size": args.batch_size, "seed": args.seed,
        "validation_macro_f1": float(np.mean([r["validation_all"]["f1"] for r in per_category])),
        "validation_macro_ap": float(np.mean([r["validation_all"]["average_precision"] for r in per_category])),
        "per_category": per_category,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save({"state_dict": model.cpu().state_dict(), "input_dim": x_val.shape[1],
                "hidden": args.hidden, "dropout": args.dropout}, out / "model.pt")
    print(f"{name}: macro-F1={summary['validation_macro_f1']:.4f}, "
          f"macro-AP={summary['validation_macro_ap']:.4f}; saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ocr-top-k", type=int, default=2048)
    parser.add_argument("--numeric-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=467)
    parser.add_argument(
        "--models", nargs="+", choices=("image_only", "multimodal", "ocr_only"),
        default=["image_only", "multimodal"],
        help="Model(s) to train; defaults to the original image-only and multimodal runs",
    )
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.epochs <= 0 or args.batch_size <= 0 or args.hidden < 2 or args.ocr_top_k <= 0:
        parser.error("epochs, batch-size, ocr-top-k must be positive and hidden >= 2")
    if not (0 <= args.dropout < 1) or args.lr <= 0 or args.numeric_weight <= 0:
        parser.error("dropout must be in [0,1); lr/numeric-weight must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    data = load_matrices(args.root, args.ocr_top_k, args.numeric_weight)
    for name, output_name in (("multimodal", "clip_ocr_mlp"),
                              ("ocr_only", "ocr_mlp")):
        if name in args.models:
            selection_path = args.root / "outputs" / output_name / "selected_tfidf_indices.npy"
            selection_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(selection_path, data["selected_tfidf"])
    y_train, y_val = data["labels"]
    feature_keys = {"image_only": "clip", "multimodal": "fusion", "ocr_only": "ocr_only"}
    for name in args.models:
        x_train, x_val = data[feature_keys[name]]
        print(f"\nTraining {name}: train={x_train.shape}, val={x_val.shape}", flush=True)
        
        torch.manual_seed(args.seed)
        model, epoch = train_one(name, x_train, x_val, y_train, y_val, args, device)
        save_evaluation(name, model, x_val, data, args, device, epoch)


if __name__ == "__main__":
    main()
