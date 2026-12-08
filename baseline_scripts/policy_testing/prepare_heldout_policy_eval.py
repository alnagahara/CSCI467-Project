from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path

CATEGORIES = ("location", "contact", "identity_document")
GROUPS = (*CATEGORIES, "none")
SCENARIOS = ("owner_authorized", "third_party_unauthorized", "context_unknown")
DEFAULT_QUOTAS = {"location": 12, "contact": 12, "identity_document": 13, "none": 13}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_category_labels(root: Path) -> dict[str, set[str]]:
                                                                              
    source = root / "baseline_scripts/OCR_testing/train_ocr_baseline.py"
    if not source.is_file():
        raise FileNotFoundError(f"Cannot find source of truth for CATEGORY_LABELS: {source}")
    parsed = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    raw = None
    for node in parsed.body:
        expr = None
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CATEGORY_LABELS" for t in node.targets):
            expr = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "CATEGORY_LABELS":
            expr = node.value
        if expr is not None:
            try:
                raw = ast.literal_eval(expr)
            except (ValueError, TypeError, SyntaxError, MemoryError):
                pass
            break
    if raw is None:
        
        spec = importlib.util.spec_from_file_location("stage1_label_source", source)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load CATEGORY_LABELS from {source}")
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(source.parent))
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise RuntimeError(
                "Could not load CATEGORY_LABELS. Verify the Stage 1 OCR training environment. "
                f"Source: {source}. Original error: {exc}"
            ) from exc
        finally:
            sys.path.pop(0)
        raw = getattr(module, "CATEGORY_LABELS", None)

    if not isinstance(raw, dict) or any(k not in raw for k in CATEGORIES):
        raise ValueError(f"CATEGORY_LABELS must be a mapping with keys {CATEGORIES}; found {type(raw).__name__}")
    answer = {}
    for category in CATEGORIES:
        labels = raw[category]
        if not isinstance(labels, (set, list, tuple)) or not labels:
            raise ValueError(f"CATEGORY_LABELS[{category!r}] must be a nonempty label collection")
        answer[category] = {str(label).strip() for label in labels}
    if any(not label for labels in answer.values() for label in labels):
        raise ValueError("Empty label in CATEGORY_LABELS")
    return answer


def extract_label_names(value) -> set[str]:
                                                                                    

                                                                                 
       
    if isinstance(value, list):
        out: set[str] = set()
        for item in value:
            if isinstance(item, str):
                out.add(item.strip())
            elif isinstance(item, dict):
                key = next((k for k in ("name", "label", "label_id", "category", "attribute", "id") if isinstance(item.get(k), str)), None)
                if key is None:
                    raise ValueError(f"Unrecognized list entry in annotation labels: keys={sorted(item)}")
                out.add(item[key].strip())
            else:
                raise ValueError(f"Unexpected annotation label entry: {type(item).__name__}")
        return out
    if isinstance(value, dict):
        out = set()
        for key, v in value.items():
            if v is False or v is None or v == 0 or v == "0":
                continue
            if isinstance(v, dict):
                if any(v.get(k) in (False, 0, "0", "no") for k in ("present", "value", "positive")):
                    continue
            elif not isinstance(v, (bool, int, float, str, list)):
                raise ValueError(f"Unexpected value type in annotation labels map: {type(v).__name__}")
            out.add(str(key).strip())
        return out
    raise ValueError(f"Unexpected annotation 'labels' type: {type(value).__name__}")


def read_existing_ids(paths: list[Path]) -> tuple[set[str], list[str]]:
    ids: set[str] = set()
    checked: list[str] = []
    for path in paths:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if "image_id" not in (reader.fieldnames or []):
                raise ValueError(f"Missing image_id column in prior benchmark: {path}")
            for row in reader:
                id_ = Path((row.get("image_id") or "").strip()).stem
                if id_:
                    ids.add(id_)
        checked.append(str(path))
    return ids, checked


def write_csv(path: Path, fields: list[str], rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=1467)
    p.add_argument("--quota", action="append", default=[], metavar="GROUP=COUNT",
                   help="Override group size; repeat per group. Defaults: 12/12/13/13 = 50 images")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    root = args.root.resolve()
    output_dir = (args.output_dir or (root / "outputs/policy_eval_heldout50")).resolve()
    image_root = root / "datasets/extracted/test2017"
    annotation_root = root / "datasets/extracted/test2017_anno/test2017"
    if not image_root.is_dir() or not annotation_root.is_dir():
        p.error(f"Expected image directory {image_root} and annotation directory {annotation_root}")

    quotas = dict(DEFAULT_QUOTAS)
    for entry in args.quota:
        if "=" not in entry:
            p.error(f"--quota expects GROUP=COUNT; received {entry}")
        k, v = entry.split("=", 1)
        if k not in GROUPS or not v.isdecimal():
            p.error(f"Invalid --quota {entry!r}; groups={GROUPS}")
        quotas[k] = int(v)
    if any(n < 1 for n in quotas.values()):
        p.error("All four quota counts must be positive")

    label_map = get_category_labels(root)
    label_source = root / "baseline_scripts/OCR_testing/train_ocr_baseline.py"
    print("Stage 1 label groups:", {k: sorted(v) for k, v in label_map.items()})

    prior_paths = [
        root / "outputs/policy_eval_v1/caption_policy_annotations.csv",
        root / "outputs/policy_eval_v1/image_review_manifest.csv",
        root / "outputs/policy_pilot_v1/caption_policy_template.csv",
        root / "outputs/policy_pilot_v1/sample_manifest.csv",
    ]
    excluded, prior_present = read_existing_ids(prior_paths)

    image_by_id: dict[str, Path] = {}
    for file in sorted(image_root.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in EXTENSIONS:
            continue
        image_id = file.stem
        if image_id in image_by_id:
            raise ValueError(f"Duplicate test image ID {image_id!r}: {file} and {image_by_id[image_id]}")
        image_by_id[image_id] = file

    groups: dict[str, list[str]] = {k: [] for k in GROUPS}
    image_labels: dict[str, set[str]] = {}
    counts = Counter()
    anno_files = sorted(annotation_root.rglob("*.json"))
    for path in anno_files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or "labels" not in doc:
            raise ValueError(f"Annotation missing 'labels': {path}")
        image_id = Path(str(doc.get("id") or path.stem)).stem
        if image_id != path.stem:
            raise ValueError(f"Annotation id/file mismatch: {path}, {image_id}")
        if image_id not in image_by_id:
            counts["missing_image"] += 1
            continue
        if image_id in excluded:
            counts["previously_used"] += 1
            continue
        label_set = extract_label_names(doc["labels"])
        image_labels[image_id] = label_set
        positive = [cat for cat in CATEGORIES if label_set & label_map[cat]]
        if len(positive) > 1:
            counts["multi_category_excluded"] += 1
            continue
        group = positive[0] if positive else "none"
        groups[group].append(image_id)

    print("Test annotation files:", len(anno_files))
    print("Test image files:", len(image_by_id))
    print("Excluded previously used IDs:", len(excluded), "(actually encountered:", counts["previously_used"], ")")
    print("Annotations with missing images:", counts["missing_image"])
    print("Multi-category exclusions:", counts["multi_category_excluded"])
    print("Eligible per group:", {k: len(v) for k, v in groups.items()})
    if sum(len(v) for v in groups.values()) == 0:
        raise ValueError("No eligible images; check annotation label encoding and group mapping")
    for cat in CATEGORIES:
        if not groups[cat]:
            raise ValueError(f"No eligible {cat} positives detected; inspect CATEGORY_LABELS and test JSON labels before sampling")
    for group in GROUPS:
        if len(groups[group]) < quotas[group]:
            raise ValueError(f"Not enough eligible {group} images: {len(groups[group])} for {quotas[group]} requested")

    rng = random.Random(args.seed)
    selected = [(group, image_id)
                for group in GROUPS
                for image_id in rng.sample(sorted(groups[group]), quotas[group])]
    if len({image_id for _, image_id in selected}) != len(selected):
        raise AssertionError("Duplicate images in sample")
    if {image_id for _, image_id in selected} & excluded:
        raise AssertionError("Development images leaked into test selection")

    print("Selected per group:", quotas)
    print("Images:", len(selected), "| Scenarios:", 3 * len(selected), "| Platform decisions:", 6 * len(selected))
    print("Output directory:", output_dir)
    if args.dry_run:
        print("DRY RUN PASS: no files created")
        return 0

    names = ["heldout_50_image_manifest.csv", "heldout_150_annotation_template.csv",
             "heldout_sampling_audit.csv", "heldout_sampling_provenance.json"]
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = [str(output_dir / n) for n in names if (output_dir / n).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing held-out files: {existing}")

    manifest = []
    annotations = []
    audit = []
    for group, image_id in selected:
        image_path = image_by_id[image_id].relative_to(root).as_posix()
        manifest.append({"image_id": image_id, "image_path": image_path})
        audit.append({"image_id": image_id, "sampling_stratum": group,
                      **{f"{cat}_true": int(bool(image_labels[image_id] & label_map[cat]))
                         for cat in CATEGORIES}})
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
    write_csv(output_dir / names[0], list(manifest[0]), manifest)
    write_csv(output_dir / names[1], list(annotations[0]), annotations)
    write_csv(output_dir / names[2], list(audit[0]), audit)
    provenance = {
        "purpose": "Held-out VISPR test split, stratified by original Stage-1 true label mapping, not predictions",
        "seed": args.seed,
        "quotas": quotas,
        "num_images": len(selected),
        "num_scenarios": len(annotations),
        "num_platform_decisions": len(annotations) * 2,
        "categories": {k: sorted(v) for k, v in label_map.items()},
        "category_source": str(label_source.relative_to(root)),
        "category_source_sha256": sha256_file(label_source),
        "prior_exclusion_sources": prior_present,
        "test_annotation_root": str(annotation_root.relative_to(root)),
        "test_image_root": str(image_root.relative_to(root)),
        "selected_image_ids": [image_id for _, image_id in selected],
        "missing_image_count": counts["missing_image"],
        "multicategory_excluded_count": counts["multi_category_excluded"],
        "annotation_template_has_gold_labels": False,
    }
    (output_dir / names[3]).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("Created:")
    for n in names:
        print("  ", output_dir / n)
    print("Annotate manually BEFORE running any policy model. Keep sampling audit separate from annotators.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
