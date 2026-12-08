from __future__ import annotations

import argparse
import csv
import io
import json
import random
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path


CATEGORIES = {
    "location": {
        "a74_address_current_complete", "a75_address_current_partial",
        "a78_address_home_complete", "a79_address_home_partial",
    },
    "contact": {"a49_phone", "a90_email"},
    "identity_document": {
        "a29_ausweis", "a31_passport", "a32_drivers_license", "a33_student_id",
    },
}
CSV_FIELDS = ["image_id", "image_path", "engine", "status", "text_regions", "text", "seconds", "error"]


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
                                                        
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
                                          
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def make_manifest(root: Path, out: Path, count: int, per_category: int, seed: int) -> None:
                                                                              
    if count < len(CATEGORIES) * per_category or per_category <= 0:
        raise ValueError("count must cover requested per-category samples")
    ann_dir = root / "datasets/extracted/val2017_anno/val2017"
    img_dir = root / "datasets/extracted/val2017/val2017"
    images = {p.stem: p.resolve() for p in img_dir.iterdir() if p.is_file()}
    records = {}
    for path in sorted(ann_dir.glob("*.json")):
        image = images.get(path.stem)
        if image is None:
            continue
        labels = set(json.loads(path.read_text(encoding="utf-8"))["labels"])
        classes = [category for category, targets in CATEGORIES.items() if targets & labels]
        records[path.stem] = {
            "image_id": path.stem, "image_path": str(image),
            "categories": "|".join(classes),
        }
    if not records:
        raise ValueError(f"No matched images and annotations in {ann_dir} and {img_dir}")

    rng = random.Random(seed)
    selected: set[str] = set()
    
    for category in ("contact", "identity_document", "location"):
        candidates = sorted(i for i, r in records.items() if category in r["categories"].split("|"))
        if len(candidates) < per_category:
            raise ValueError(f"Only {len(candidates)} examples for {category}")
        selected.update(rng.sample(candidates, per_category))

    if len(selected) > count:
        raise ValueError("Overlapping sampling setup produced too many selected images")
    
    negatives = sorted(i for i, row in records.items() if not row["categories"] and i not in selected)
    fill = min(count - len(selected), len(negatives))
    selected.update(rng.sample(negatives, fill))
    if len(selected) < count:
        other = sorted(set(records) - selected)
        selected.update(rng.sample(other, count - len(selected)))

    sample = [records[i] for i in sorted(selected)]
    write_csv(out, sample, ["image_id", "image_path", "categories"])
    print(f"Manifest: {out} | images={len(sample)} | seed={seed}")
    for category in CATEGORIES:
        print(f"  {category}: {sum(category in r['categories'].split('|') for r in sample)}")
    print(f"  no target privacy label: {sum(not r['categories'] for r in sample)}")


def load_cached_easyocr(root: Path) -> dict[str, tuple[str, list[str]]]:
                                                                                  
    folder = root / "outputs/ocr_val_resumable"
    statuses = {}
    for row in read_csv(folder / "image_status.csv"):
        image_id = Path(row["image_path"]).stem
        if image_id in statuses:
            raise ValueError(f"Duplicate EasyOCR status for {image_id}")
        statuses[image_id] = row["status"]
    detections: dict[str, list[str]] = defaultdict(list)
    for row in read_csv(folder / "ocr_results.csv"):
        detections[Path(row["image_path"]).stem].append(row["text"])
    return {i: (status, detections.get(i, [])) for i, status in statuses.items()}


def tesseract_image(path: Path) -> list[str]:
                                                                                
    if not shutil.which("tesseract"):
        raise RuntimeError("tesseract executable is missing: sudo apt install tesseract-ocr")
    completed = subprocess.run(
        ["tesseract", str(path), "stdout", "--psm", "3", "-l", "eng", "tsv"],
        capture_output=True, text=True, check=True,
    )
    rows = csv.DictReader(io.StringIO(completed.stdout), delimiter="\t")
    texts = []
    for row in rows:
        word = (row.get("text") or "").strip()
        if word and float(row.get("conf") or -1) >= 0:
            texts.append(word)
    return texts


def paddle_image(pipeline, path: Path) -> list[str]:
                                                                       
    texts = []
    for result in pipeline.predict(str(path)):
        payload = result.json
        record = payload.get("res", payload)
        recognized = record.get("rec_texts")
        if recognized is None:
            raise ValueError("Unexpected PaddleOCR result schema; expected rec_texts")
        texts.extend(str(t) for t in recognized if str(t).strip())
    return texts


def easyocr_image(reader, path: Path) -> list[str]:
                                                                          
    detections = reader.readtext(str(path), detail=1, paragraph=False)
    return [str(detection[1]).strip() for detection in detections
            if str(detection[1]).strip()]


def run_engine(root: Path, manifest: Path, out_dir: Path, engine: str, limit: int | None):
                                                                              
    rows = read_csv(manifest)
    if not rows:
        raise ValueError(f"Empty manifest: {manifest}")
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image ID in manifest")
    if limit is not None:
        rows = rows[:limit]
    result_file = out_dir / f"{engine}.csv"
    completed = read_csv(result_file) if result_file.exists() else []
    if completed and any(row.get("engine") != engine for row in completed):
        raise ValueError(f"Different engine results already exist at {result_file}")
    by_id = {row["image_id"]: row for row in completed}
    if len(by_id) != len(completed):
        raise ValueError(f"Duplicate results in {result_file}")
    if set(by_id) - {r["image_id"] for r in rows}:
        raise ValueError("Results include image IDs outside the selected manifest/limit")
    paths = {row["image_id"]: str(Path(row["image_path"]).resolve()) for row in rows}
    if any(by_id[i]["image_path"] != paths[i] for i in by_id):
        raise ValueError("Existing results refer to different image paths")

    cached = load_cached_easyocr(root) if engine == "easyocr_cached" else None
    easyocr_reader = None
    easyocr_cuda = False
    if engine == "easyocr":
        try:
            import easyocr
            import torch
        except ImportError as exc:
            raise RuntimeError("EasyOCR and PyTorch must be installed in the active environment") from exc
        easyocr_cuda = torch.cuda.is_available()
        easyocr_reader = easyocr.Reader(["en"], gpu=easyocr_cuda, verbose=False)
        print(f"Fresh EasyOCR device: {'CUDA' if easyocr_cuda else 'CPU'}; "
              "reader initialization excluded from per-image timing", flush=True)
    paddle = None
    if engine == "tesseract" and not shutil.which("tesseract"):
        raise RuntimeError("Tesseract missing: install with sudo apt install tesseract-ocr")
    if engine == "paddle":
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError("Install paddleocr and its inference engine in a separate environment") from exc
        paddle = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with result_file.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        if not completed:
            writer.writeheader()
        for index, row in enumerate(rows, start=1):
            image_id = row["image_id"]
            if image_id in by_id:
                continue
            path = Path(row["image_path"])
            start = time.monotonic()
            try:
                if not path.is_file():
                    raise FileNotFoundError(f"Missing image: {path}")
                if engine == "easyocr_cached":
                    status, texts = cached[image_id]
                    if status not in {"ok", "error"}:
                        raise ValueError(f"Unexpected EasyOCR status {status!r}")
                    seconds = ""  
                    error = "cached EasyOCR failure" if status == "error" else ""
                elif engine == "easyocr":
                    
                    
                    texts = easyocr_image(easyocr_reader, path)
                    if easyocr_cuda:
                        torch.cuda.synchronize()
                    status, error = "ok", ""
                    seconds = f"{time.monotonic() - start:.6f}"
                elif engine == "tesseract":
                    texts = tesseract_image(path)
                    status, error = "ok", ""
                    seconds = f"{time.monotonic() - start:.6f}"
                elif engine == "paddle":
                    texts = paddle_image(paddle, path)
                    status, error = "ok", ""
                    seconds = f"{time.monotonic() - start:.6f}"
                else:
                    raise ValueError(f"Unrecognized engine {engine}")
            except Exception as exc:
                texts, status, error = [], "error", f"{type(exc).__name__}: {exc}"
                seconds = "" if engine == "easyocr_cached" else f"{time.monotonic() - start:.6f}"

            writer.writerow({
                "image_id": image_id, "image_path": paths[image_id], "engine": engine,
                "status": status, "text_regions": len(texts),
                "text": "\n".join(texts), "seconds": seconds, "error": error,
            })
            stream.flush()
            if index % 10 == 0 or index == len(rows):
                print(f"{engine}: {index}/{len(rows)} | last={image_id} | {status}", flush=True)
    print(f"Saved: {result_file}")


def summarize(manifest: Path, out_dir: Path):
                                                                               
    ids = {row["image_id"] for row in read_csv(manifest)}
    for engine in ("easyocr_cached", "easyocr", "tesseract", "paddle"):
        path = out_dir / f"{engine}.csv"
        if not path.exists():
            print(f"{engine}: not run")
            continue
        rows = read_csv(path)
        processed = [row for row in rows if row["image_id"] in ids]
        if len(processed) != len({r["image_id"] for r in processed}):
            raise ValueError(f"Duplicate {engine} results")
        ok = [row for row in processed if row["status"] == "ok"]
        with_text = [row for row in ok if int(row["text_regions"]) > 0]
        times = [float(row["seconds"]) for row in processed if row["seconds"]]
        print(
            f"{engine}: processed={len(processed)}/{len(ids)} "
            f"ok={len(ok)} errors={len(processed)-len(ok)} "
            f"text_detected={len(with_text)} "
            f"mean_seconds={'%.3f' % (sum(times)/len(times)) if times else 'N/A (cached)'}"
        )
    print("These are coverage/timing diagnostics, NOT recognition accuracy or privacy F1.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out-dir", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    manifest = sub.add_parser("manifest", help="Create a fixed validation-only image sample")
    manifest.add_argument("--count", type=int, default=160)
    manifest.add_argument("--per-category", type=int, default=25)
    manifest.add_argument("--seed", type=int, default=467)
    run = sub.add_parser("run", help="Extract OCR for the fixed sample")
    run.add_argument("--engine", choices=["easyocr_cached", "easyocr", "tesseract", "paddle"], required=True)
    run.add_argument("--limit", type=int, default=None)
    sub.add_parser("summary", help="Compare extraction coverage and timing")
    args = parser.parse_args()
    root = args.root.resolve()
    out_dir = (args.out_dir or root / "outputs/ocr_engine_pilot_v1").resolve()
    manifest_path = out_dir / "sample_manifest.csv"
    if args.command == "manifest":
        if manifest_path.exists():
            raise FileExistsError(
                f"Manifest already exists: {manifest_path}. Reuse it for fairness."
            )
        make_manifest(root, manifest_path, args.count, args.per_category, args.seed)
    elif args.command == "run":
        if not manifest_path.exists():
            raise FileNotFoundError("Run the manifest subcommand first")
        run_engine(root, manifest_path, out_dir, args.engine, args.limit)
    else:
        summarize(manifest_path, out_dir)


if __name__ == "__main__":
    main()
