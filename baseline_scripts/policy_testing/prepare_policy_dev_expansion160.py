from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

GROUPS = ("location", "contact", "identity_document", "none")
CATEGORIES = GROUPS[:3]
SCENARIOS = ("owner_authorized", "third_party_unauthorized", "context_unknown")
LABEL_FIELDS = ["image_id", "stratum", "scenario", "image_description_deidentified",
                "caption_deidentified", "context_owner", "context_authorization",
                "context_publicly_available", "x_gold_label", "x_policy_clause_or_reason",
                "reddit_gold_label", "reddit_policy_clause_or_reason"]


def read_csv(path: Path, required: tuple[str, ...] = ()) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        r = csv.DictReader(stream)
        actual = set(r.fieldnames or ())
        missing = set(required) - actual
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        rows = list(r)
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def ids_from(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {Path(r["image_id"].strip()).stem for r in read_csv(path, ("image_id",))}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_rows(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def select(rows: list[dict], path_by_id: dict[str, str], excluded: set[str],
           *, per_group: int, seed: int, root: Path, check_paths: bool = True):
    pools = {k: [] for k in GROUPS}
    counts = Counter()
    seen = set()
    for row in rows:
        img = Path(row["image_id"].strip()).stem
        if img in seen:
            raise ValueError(f"Duplicate Stage 1 validation row: {img}")
        seen.add(img)
        if img in excluded:
            counts["excluded_prior"] += 1
            continue
        if img not in path_by_id:
            counts["missing_manifest"] += 1
            continue
        candidate_path = Path(path_by_id[img])
        if check_paths and not (candidate_path if candidate_path.is_absolute() else root / candidate_path).is_file():
            counts["missing_image_file"] += 1
            continue
        flags = []
        for cat in CATEGORIES:
            flag = row[f"{cat}_true"].strip()
            if flag not in ("0", "1"):
                raise ValueError(f"Unexpected {cat}_true={flag!r} for {img}; required 0 or 1")
            if flag == "1":
                flags.append(cat)
        if len(flags) > 1:
            counts["multi_category_excluded"] += 1
            continue
        pools[flags[0] if flags else "none"].append(img)
    rng = random.Random(seed)
    
    
    
    
    target = per_group * len(GROUPS)
    available = {cat: len(pools[cat]) for cat in GROUPS}
    if sum(available.values()) < target:
        raise ValueError(f"Only {sum(available.values())} eligible validation images across "
                         f"all exclusive groups; need {target}. Pools: {available}")
    quotas = {cat: min(per_group, available[cat]) for cat in GROUPS}
    remaining = target - sum(quotas.values())
    while remaining:
        candidates = [cat for cat in GROUPS if quotas[cat] < available[cat]]
        if not candidates:
            raise ValueError(f"No capacity to redistribute {remaining} slots. Pools: {available}")
        
        
        chosen = min(candidates, key=lambda cat: (quotas[cat], GROUPS.index(cat)))
        quotas[chosen] += 1
        remaining -= 1
    selected = []
    for cat in GROUPS:
        selected.extend((cat, i) for i in rng.sample(sorted(pools[cat]), quotas[cat]))
    assert len(selected) == target
    assert len({i for _, i in selected}) == len(selected)
    assert not ({i for _, i in selected} & excluded)
    return selected, available, dict(counts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--seed", type=int, default=2467)
    ap.add_argument("--per-group", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    if args.per_group != 40:
        ap.error("This protocol targets exactly 160 NEW development images: --per-group must be 40")
    output = (args.output_dir or root / "outputs/policy_eval_dev160").resolve()
    stage1 = root / "outputs/clip_ocr_mlp/validation_predictions.csv"
    paths = root / "outputs/clip_val/image_paths.csv"
    dev = root / "outputs/policy_eval_v1/caption_policy_annotations.csv"
    test = root / "outputs/policy_eval_heldout50/heldout_50_image_manifest.csv"
    pilot = root / "outputs/policy_pilot_v1/caption_policy_template.csv"
    pilot_manifest = root / "outputs/policy_pilot_v1/sample_manifest.csv"
    other_dev_manifest = root / "outputs/policy_eval_v1/image_review_manifest.csv"

    original_dev = ids_from(dev)
    heldout = ids_from(test)
    if len(original_dev) != 40 or len(heldout) != 50:
        raise ValueError(f"Expected existing benchmark of 40 dev and 50 held-out images; "
                         f"found {len(original_dev)} and {len(heldout)}. Check paths before sampling.")
    if original_dev & heldout:
        raise ValueError("Original development and held-out image IDs overlap")
    exclusion_sources = (dev, test, pilot, pilot_manifest, other_dev_manifest)
    exclusion = set().union(*(ids_from(p) for p in exclusion_sources))

    pred_rows = read_csv(stage1, ("image_id", *(f"{k}_true" for k in CATEGORIES)))
    manifest_rows = read_csv(paths, ("image_path",))
    path_by_id = {}
    for item in manifest_rows:
        imgpath = item["image_path"].strip()
        img = Path(imgpath).stem
        if img in path_by_id:
            raise ValueError(f"Duplicate validation image in manifest: {img}")
        path_by_id[img] = imgpath
    selected, counts, filtered = select(pred_rows, path_by_id, exclusion,
                                        per_group=args.per_group, seed=args.seed, root=root)
    new_ids = {i for _, i in selected}
    assert not (new_ids & original_dev or new_ids & heldout)
    total = len(original_dev | heldout | new_ids)
    if total != 250:
        raise AssertionError(f"Total benchmark should be 250 distinct images, got {total}")
    print("Existing development images:", len(original_dev))
    print("Existing held-out images:", len(heldout))
    print("Excluded IDs (including pilot):", len(exclusion))
    selected_counts = dict(Counter(group for group, _ in selected))
    print("Eligible validation images per exclusive category:", counts)
    print("Selected validation images per exclusive category:", selected_counts)
    if any(selected_counts.get(k, 0) != args.per_group for k in GROUPS):
        print("NOTE: A rare group lacked 40 eligible examples. The shortfall was redistributed "
              "without duplicating images; final quotas recorded in provenance.")
    print("Filtered counts:", filtered)
    print("NEW development images:", len(selected))
    print("NEW annotation scenarios:", 3 * len(selected))
    print("NEW platform labels to annotate:", 6 * len(selected))
    print("TOTAL distinct benchmark images:", total)
    print("TOTAL scenarios:", total * 3)
    print("TOTAL platform assessments:", total * 6)
    print("Output directory:", output)
    if args.dry_run:
        print("DRY RUN PASS: no files created")
        return 0

    names = ("dev_160_image_manifest.csv", "dev_480_annotation_template.csv",
             "dev_sampling_audit.csv", "dev_sampling_provenance.json")
    if any((output / name).exists() for name in names):
        raise FileExistsError("Refusing to overwrite existing 160-image sampling files in " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    manifest, audit, template = [], [], []
    for group, img in selected:
        manifest.append({"image_id": img, "image_path": path_by_id[img]})
        audit.append({"image_id": img, "sampling_stratum": group,
                      **{f"{k}_true": int(k == group) for k in CATEGORIES}})
        for scenario in SCENARIOS:
            row = {field: "" for field in LABEL_FIELDS}
            row.update({"image_id": img, "scenario": scenario})
            template.append(row)
    write_rows(output / names[0], ["image_id", "image_path"], manifest)
    write_rows(output / names[1], LABEL_FIELDS, template)
    write_rows(output / names[2], ["image_id", "sampling_stratum", *(f"{k}_true" for k in CATEGORIES)], audit)
    provenance = {
        "benchmark_design": "200 validation-development + 50 held-out test = 250 distinct images",
        "selection": "160 additional validation images; aim for 40 per group, cap groups with insufficient eligible images, redistribute deficit to other exclusive groups using a deterministic balanced rule; uses VISPR labels, not model predictions",
        "target_per_exclusive_group": args.per_group,
        "eligible_per_exclusive_group": counts,
        "selected_per_exclusive_group": selected_counts,
        "quota_shortfall_from_original_plan": {k: max(0, args.per_group - selected_counts.get(k, 0)) for k in GROUPS},
        "seed": args.seed,
        "image_counts": {"existing_dev": 40, "new_dev": 160, "heldout_test": 50, "total": 250},
        "scenario_counts": {"new": 480, "total": 750},
        "platform_assessments": {"new": 960, "total": 1500},
        "validation_predictions_path": str(stage1.relative_to(root)),
        "validation_predictions_sha256": sha256(stage1),
        "image_manifest_path": str(paths.relative_to(root)),
        "image_manifest_sha256": sha256(paths),
        "exclusion_sources": [str(p.relative_to(root)) for p in exclusion_sources if p.is_file()],
        "original_dev_ids": sorted(original_dev),
        "heldout_test_ids": sorted(heldout),
        "selected_new_ids": [img for _, img in selected],
        "no_gold_labels_generated": True,
    }
    (output / names[3]).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("Created:")
    for name in names:
        print("  ", output / name)
    print("IMPORTANT: Annotate independently before model inference; do not show sampling audit to annotators.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
