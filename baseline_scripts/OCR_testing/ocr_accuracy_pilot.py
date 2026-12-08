from __future__ import annotations

import argparse
import csv
import json
import random
import unicodedata
from pathlib import Path


ENGINES = ("easyocr", "tesseract", "paddle")
ANNOTATION_NAME = "ocr_accuracy_ground_truth.csv"
ANNOTATION_COLUMNS = ("image_id", "image_path", "categories", "status", "ground_truth_text")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, records: list[dict], fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(records)


def normalize(text: str) -> str:
                                                                                      
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def edit_distance(a, b) -> int:
                                                                  
    if len(b) > len(a):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, start=1):
        current = [i]
        for j, right in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def select_sample(manifest: list[dict], count: int, seed: int) -> list[dict]:
                                                                                 
    if count <= 0 or count > len(manifest):
        raise ValueError(f"Count must be between 1 and {len(manifest)}")
    ids = [row["image_id"] for row in manifest]
    if len(ids) != len(set(ids)):
        raise ValueError("Manifest contains duplicate image IDs")
    rng = random.Random(seed)
    by_id = {row["image_id"]: row for row in manifest}
    selected: set[str] = set()
    per_category = count // 4
    for category in ("contact", "identity_document", "location"):
        candidates = sorted(row["image_id"] for row in manifest
                            if category in row["categories"].split("|")
                            and row["image_id"] not in selected)
        selected.update(rng.sample(candidates, min(per_category, len(candidates))))
    negatives = sorted(row["image_id"] for row in manifest
                       if not row["categories"] and row["image_id"] not in selected)
    selected.update(rng.sample(negatives, min(count - len(selected), len(negatives))))
    remaining = sorted(set(ids) - selected)
    selected.update(rng.sample(remaining, count - len(selected)))
    return [by_id[image_id] for image_id in sorted(selected)]


def prepare(out_dir: Path, count: int, seed: int) -> None:
    manifest_path = out_dir / "sample_manifest.csv"
    manifest = read_csv(manifest_path)
    selected = select_sample(manifest, count, seed)
    output = out_dir / ANNOTATION_NAME
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing annotations: {output}")
    rows = [{"image_id": row["image_id"], "image_path": row["image_path"],
             "categories": row["categories"], "status": "", "ground_truth_text": ""}
            for row in selected]
    write_csv(output, rows, ANNOTATION_COLUMNS)
    print(f"Prepared {len(rows)} image references: {output}")
    print("For each image, set status=text and type ground_truth_text in reading order;")
    print("or status=no_text if no readable text; or status=unreadable to exclude.")
    print("Do not copy OCR predictions into ground_truth_text.")


def score(out_dir: Path) -> None:
    annotations = read_csv(out_dir / ANNOTATION_NAME)
    if not annotations:
        raise ValueError("No annotation rows found")
    if len({r["image_id"] for r in annotations}) != len(annotations):
        raise ValueError("Duplicate annotated image IDs")

    text_rows, no_text_rows, pending, excluded = [], [], [], []
    for row in annotations:
        status = row["status"].strip().lower()
        reference = row["ground_truth_text"]
        if status == "text":
            if not normalize(reference):
                raise ValueError(f"Missing ground_truth_text for {row['image_id']}")
            text_rows.append(row)
        elif status == "no_text":
            if reference.strip():
                raise ValueError(f"no_text row must have blank transcription: {row['image_id']}")
            no_text_rows.append(row)
        elif status == "unreadable":
            excluded.append(row)
        elif not status:
            pending.append(row)
        else:
            raise ValueError(f"Unexpected status {status!r} for {row['image_id']}")
    if not text_rows:
        raise ValueError("No transcribed text images yet; complete at least one row")

    per_image = []
    report = {
        "sample_images": len(annotations), "text_images": len(text_rows),
        "no_text_images": len(no_text_rows), "unreadable_excluded": len(excluded),
        "pending": len(pending), "normalization": "NFKC, casefold, collapsed whitespace; punctuation retained",
        "selection": "Seeded privacy-category-enriched subsample of fixed 160-image validation manifest",
        "engines": {},
    }
    active = text_rows + no_text_rows
    for engine in ENGINES:
        records = read_csv(out_dir / f"{engine}.csv")
        by_id = {r["image_id"]: r for r in records}
        if len(by_id) != len(records):
            raise ValueError(f"Duplicate {engine} results")
        missing = [r["image_id"] for r in active if r["image_id"] not in by_id]
        if missing:
            raise ValueError(f"{engine} missing results for {missing}")
        char_edits = char_total = word_edits = word_total = 0
        macro_cer = macro_wer = 0.0
        model_errors = false_text = 0
        for row in active:
            result = by_id[row["image_id"]]
            prediction = normalize(result["text"] if result["status"] == "ok" else "")
            model_errors += result["status"] != "ok"
            if row["status"].strip().lower() == "no_text":
                false_text += bool(prediction)
                continue
            target = normalize(row["ground_truth_text"])
            cd = edit_distance(target, prediction)
            wd = edit_distance(target.split(), prediction.split())
            char_edits += cd
            char_total += len(target)
            word_edits += wd
            word_total += len(target.split())
            macro_cer += cd / len(target)
            macro_wer += wd / len(target.split())
            per_image.append({"image_id": row["image_id"], "engine": engine,
                              "cer": round(cd / len(target), 6),
                              "wer": round(wd / len(target.split()), 6),
                              "ocr_status": result["status"]})
        n = len(text_rows)
        report["engines"][engine] = {
            "corpus_cer": char_edits / char_total,
            "corpus_wer": word_edits / word_total,
            "mean_image_cer": macro_cer / n,
            "mean_image_wer": macro_wer / n,
            "character_edits": char_edits, "reference_characters": char_total,
            "word_edits": word_edits, "reference_words": word_total,
            "false_text_detections_on_no_text": int(false_text),
            "no_text_images": len(no_text_rows),
            "processing_errors_in_evaluated_images": int(model_errors),
        }
        print(f"{engine}: CER={char_edits / char_total:.3f} "
              f"WER={word_edits / word_total:.3f} "
              f"(n_text={n}; false_text={false_text}/{len(no_text_rows)})")

    metrics_path = out_dir / "ocr_accuracy_metrics.json"
    details_path = out_dir / "ocr_accuracy_per_image.csv"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv(details_path, per_image, ("image_id", "engine", "cer", "wer", "ocr_status"))
    print(f"Saved {metrics_path} and {details_path}")
    if pending:
        print(f"NOTE: {len(pending)} rows still pending; scores use completed rows only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out-dir", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--count", type=int, default=20)
    prep.add_argument("--seed", type=int, default=467)
    sub.add_parser("score")
    args = parser.parse_args()
    root = args.root.resolve()
    out_dir = (args.out_dir or root / "outputs/ocr_engine_pilot_v1").resolve()
    if args.command == "prepare":
        prepare(out_dir, args.count, args.seed)
    else:
        score(out_dir)


if __name__ == "__main__":
    main()
