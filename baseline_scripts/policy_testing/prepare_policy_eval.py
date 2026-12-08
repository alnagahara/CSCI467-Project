from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

CATEGORIES = ("location", "contact", "identity_document")
GROUPS = (*CATEGORIES, "none")
SCENARIOS = ("owner_authorized", "third_party_unauthorized", "context_unknown")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    return rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--per-group", type=int, default=10,
                        help="Unique images per category, plus an equal number with no target label")
    parser.add_argument("--seed", type=int, default=1467)
    parser.add_argument("--pilot-annotations", type=Path)
    parser.add_argument("--stage1-predictions", type=Path)
    parser.add_argument("--image-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error("--per-group must be at least 1")

    root = args.root.resolve()
    prior_file = args.pilot_annotations or root / "outputs/policy_pilot_v1/caption_policy_template.csv"
    stage1_file = args.stage1_predictions or root / "outputs/clip_ocr_mlp/validation_predictions.csv"
    manifest_file = args.image_manifest or root / "outputs/clip_val/image_paths.csv"
    output_dir = args.output_dir or root / "outputs/policy_eval_v1"

    prior_rows = read_csv(prior_file)
    previous_ids = {r["image_id"] for r in prior_rows}
    stage1_rows = read_csv(stage1_file)
    image_manifest_rows = read_csv(manifest_file)
    path_by_id: dict[str, str] = {}
    for row in image_manifest_rows:
        image_path = row.get("image_path", "")
        if not image_path:
            raise ValueError("Image manifest must have an image_path column")
        image_id = Path(image_path).stem
        if image_id in path_by_id:
            raise ValueError(f"Duplicate image ID in manifest: {image_id}")
        path_by_id[image_id] = image_path

    groups: dict[str, list[dict[str, str]]] = {key: [] for key in GROUPS}
    seen_stage1: set[str] = set()
    for row in stage1_rows:
        image_id = row["image_id"]
        if image_id in seen_stage1:
            raise ValueError(f"Duplicate Stage-1 prediction: {image_id}")
        seen_stage1.add(image_id)
        if image_id in previous_ids:
            continue
        if image_id not in path_by_id:
            continue
        flags = [cat for cat in CATEGORIES if row[f"{cat}_true"] == "1"]
        if len(flags) > 1:
            continue  
        key = flags[0] if flags else "none"
        groups[key].append(row)

    rng = random.Random(args.seed)
    selected: list[tuple[str, dict[str, str]]] = []
    for group in GROUPS:
        candidates = sorted(groups[group], key=lambda row: row["image_id"])
        if len(candidates) < args.per_group:
            raise ValueError(
                f"Not enough fresh {group} images: {len(candidates)} "
                f"available, {args.per_group} requested"
            )
        selected.extend((group, row) for row in rng.sample(candidates, args.per_group))

    image_ids = [row["image_id"] for _, row in selected]
    if len(set(image_ids)) != len(image_ids):
        raise AssertionError("Duplicate images in fresh sample")
    if set(image_ids) & previous_ids:
        raise AssertionError("Old pilot images leaked into new sample")

    print(f"Excluded {len(previous_ids)} prior pilot images")
    for group in GROUPS:
        print(f"  {group}: {args.per_group} of {len(groups[group])} eligible images")
    print(f"NEW images: {len(selected)}")
    print(f"Blank caption scenarios: {len(selected) * len(SCENARIOS)}")
    print(f"X/Reddit label decisions: {len(selected) * len(SCENARIOS) * 2}")
    print(f"Destination: {output_dir.resolve()}")
    if args.dry_run:
        print("DRY RUN PASS; no files created")
        return

    annotations_path = output_dir / "caption_policy_template.csv"
    manifest_path = output_dir / "image_review_manifest.csv"
    sampling_audit_path = output_dir / "sampling_audit_stage1.csv"
    for path in (annotations_path, manifest_path, sampling_audit_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing annotations/results: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    image_review = []
    sampling_audit = []
    annotations = []
    for group, row in selected:
        image_id = row["image_id"]
        image_review.append({"image_id": image_id, "image_path": path_by_id[image_id]})
        audit_row = {"image_id": image_id, "sampling_stratum": group}
        for cat in CATEGORIES:
            for suffix in ("true", "prob", "pred"):
                audit_row[f"{cat}_{suffix}"] = row[f"{cat}_{suffix}"]
        sampling_audit.append(audit_row)
        for scenario in SCENARIOS:
            annotations.append({
                "image_id": image_id,
                "stratum": "",  
                "scenario": scenario,
                "image_description_deidentified": "",
                "caption_deidentified": "",
                "context_owner": "",
                "context_authorization": "",
                "context_publicly_available": "",
                "x_gold_label": "",
                "x_policy_clause_or_reason": "",
                "reddit_gold_label": "",
                "reddit_policy_clause_or_reason": "",
            })

    write_csv(manifest_path, list(image_review[0]), image_review)
    write_csv(sampling_audit_path, list(sampling_audit[0]), sampling_audit)
    write_csv(annotations_path, list(annotations[0]), annotations)
    print("Created blank annotation template and image manifest.")
    print("Hold back sampling_audit_stage1.csv while hand-labeling to avoid model-label bias.")
    print("Do not run the evaluator until descriptions, captions, and policy labels are filled.")


if __name__ == "__main__":
    main()
