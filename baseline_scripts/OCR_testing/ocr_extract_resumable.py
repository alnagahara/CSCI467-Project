from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SCHEMA_VERSION = 1
OUTPUT_FILES = ("ocr_results.csv", "image_status.csv", "errors.csv")


def save_json_atomically(path: Path, value: object) -> None:
                                                                         
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".tmp", prefix="ocr_",
        dir=path.parent, delete=False,
    ) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def save_csv_atomically(path: Path, fields: list[str], rows: list[dict]) -> None:
                                                                     
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", suffix=".tmp",
        prefix="ocr_", dir=path.parent, delete=False,
    ) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def discover_images(source: Path, limit: int | None) -> list[str]:
                                                                      
    if source.is_file():
        candidates = [source]
    elif source.is_dir():
        candidates = sorted(
            p for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )
    else:
        raise FileNotFoundError(source)
    if limit is not None:
        candidates = candidates[:limit]
    if not candidates:
        raise ValueError(f"No supported images under {source}")
    return [str(p.resolve()) for p in candidates]


def is_cuda_failure(error: Exception) -> bool:
                                                                              
    message = str(error).lower()
    return any(word in message for word in (
        "cuda", "cudnn", "cublas", "device-side assert", "illegal memory access",
    ))


def worker_main() -> None:
                                                                          
    parser = argparse.ArgumentParser(description="Internal EasyOCR worker")
    parser.add_argument("--_worker", action="store_true")
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    parser.add_argument("--canvas-size", type=int, required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    try:
        import torch
        import easyocr

        if not args.cpu and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        reader = easyocr.Reader(["en"], gpu=not args.cpu, verbose=False)
    except Exception as exc:
        print(f"WORKER_INIT_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(4) from exc

    paths = json.loads(args.request.read_text(encoding="utf-8"))
    records = []
    for path in paths:
        mode = "cpu" if args.cpu else "gpu"
        try:
            detections = reader.readtext(path, detail=1, canvas_size=args.canvas_size)
            records.append({
                "image_path": path,
                "status": "ok",
                "mode": mode,
                "error": "",
                "detections": [
                    {"text": str(text), "confidence": float(confidence),
                     "bounding_box": repr(box)}
                    for box, text, confidence in detections
                ],
            })
        except Exception as exc:
            if not args.cpu and is_cuda_failure(exc):
                print(
                    f"WORKER_CUDA_FAILURE: {path}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                raise SystemExit(3) from exc
            records.append({
                "image_path": path,
                "status": "error",
                "mode": mode,
                "error": f"{type(exc).__name__}: {exc}",
                "detections": [],
            })

    save_json_atomically(args.response, records)


def launch_worker(
    paths: list[str], output: Path, cpu: bool, canvas_size: int,
) -> tuple[list[dict] | None, str]:
                                                                          
    with tempfile.TemporaryDirectory(prefix="ocr_worker_", dir=output / "checkpoints") as td:
        temporary = Path(td)
        request = temporary / "request.json"
        response = temporary / "response.json"
        request.write_text(json.dumps(paths), encoding="utf-8")
        command = [
            sys.executable, str(Path(__file__).resolve()), "--_worker",
            "--request", str(request), "--response", str(response),
            "--canvas-size", str(canvas_size),
        ]
        if cpu:
            command.append("--cpu")
        completed = subprocess.run(command, text=True, capture_output=True)
        detail = (completed.stderr or completed.stdout or "").strip()
        if "WORKER_INIT_ERROR:" in detail:
            raise RuntimeError(detail[-2000:])
        if completed.returncode != 0 or not response.exists():
            return None, (detail[-1200:] or f"Worker exited {completed.returncode}")

        records = json.loads(response.read_text(encoding="utf-8"))
        if not isinstance(records, list) or [r.get("image_path") for r in records] != paths:
            raise RuntimeError("Worker returned an incomplete or mismatched image list")
        return records, ""


def process_group(
    paths: list[str], output: Path, cpu_only: bool,
    canvas_size: int, fallback_canvas_size: int,
) -> list[dict]:
                                                                                    
    records, reason = launch_worker(paths, output, cpu=cpu_only, canvas_size=canvas_size)
    if records is not None:
        return records

    if len(paths) > 1:
        pivot = len(paths) // 2
        print(f"Worker failed on {len(paths)} images; retrying smaller groups. {reason[:180]}", flush=True)
        return (
            process_group(paths[:pivot], output, cpu_only, canvas_size, fallback_canvas_size)
            + process_group(paths[pivot:], output, cpu_only, canvas_size, fallback_canvas_size)
        )

    if not cpu_only:
        print(f"GPU failed for {Path(paths[0]).name}; trying CPU fallback.", flush=True)
        fallback, fallback_reason = launch_worker(
            paths, output, cpu=True, canvas_size=fallback_canvas_size,
        )
        if fallback is not None:
            for record in fallback:
                record["mode"] = "cpu_fallback"
            return fallback
        reason += f" | CPU fallback: {fallback_reason}"

    return [{
        "image_path": paths[0], "status": "error", "mode": "cpu" if cpu_only else "cpu_fallback",
        "error": reason, "detections": [],
    }]


def write_final_tables(output: Path, all_records: list[dict]) -> tuple[int, int, int]:
                                                                                
    text_rows = []
    status_rows = []
    error_rows = []
    for record in all_records:
        image = record["image_path"]
        for item in record["detections"]:
            text_rows.append({"image_path": image, **item})
        status = {
            "image_path": image, "status": record["status"],
            "mode": record["mode"], "text_regions": len(record["detections"]),
            "error": record["error"],
        }
        status_rows.append(status)
        if record["status"] != "ok":
            error_rows.append(status)

    save_csv_atomically(
        output / "ocr_results.csv", ["image_path", "text", "confidence", "bounding_box"],
        text_rows,
    )
    fields = ["image_path", "status", "mode", "text_regions", "error"]
    save_csv_atomically(output / "image_status.csv", fields, status_rows)
    save_csv_atomically(output / "errors.csv", fields, error_rows)
    return len(status_rows) - len(error_rows), len(error_rows), len(text_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cpu", action="store_true", help="Run every worker on CPU")
    parser.add_argument("--canvas-size", type=int, default=2560)
    parser.add_argument(
        "--cpu-fallback-canvas-size", type=int, default=1280,
        help="Smaller detection canvas only for isolated CPU retries",
    )
    args = parser.parse_args()
    if (
        args.chunk_size < 1 or (args.limit is not None and args.limit < 1)
        or args.canvas_size < 32 or args.cpu_fallback_canvas_size < 32
    ):
        parser.error("--chunk-size, --limit, and canvas sizes must be positive")

    paths = discover_images(args.input, args.limit)
    output = args.output.resolve()
    manifest_path = output / "manifest.json"
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "image_paths": paths,
        "chunk_size": args.chunk_size,
        "cpu_only": args.cpu,
        "canvas_size": args.canvas_size,
        "cpu_fallback_canvas_size": args.cpu_fallback_canvas_size,
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError(
                "Existing output manifest does not match these inputs/settings. "
                "Use the same flags to resume, or choose a different --output."
            )
    else:
        if any((output / name).exists() for name in OUTPUT_FILES):
            raise RuntimeError(
                "Refusing to overwrite existing OCR results without a checkpoint manifest. "
                "Choose a NEW --output directory."
            )
        output.mkdir(parents=True, exist_ok=True)
        save_json_atomically(manifest_path, manifest)

    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    chunks = [paths[i:i + args.chunk_size] for i in range(0, len(paths), args.chunk_size)]
    print(f"Images={len(paths)}, chunks={len(chunks)}, GPU={not args.cpu}", flush=True)
    for index, chunk in enumerate(chunks):
        checkpoint = checkpoint_dir / f"chunk_{index:05d}.json"
        if checkpoint.exists():
            records = json.loads(checkpoint.read_text(encoding="utf-8"))
            if [record.get("image_path") for record in records] != chunk:
                raise RuntimeError(f"Invalid checkpoint data: {checkpoint}")
            print(f"Chunk {index + 1}/{len(chunks)}: resume ({len(chunk)} images)", flush=True)
        else:
            print(f"Chunk {index + 1}/{len(chunks)}: processing {len(chunk)} images", flush=True)
            records = process_group(
                chunk, output, args.cpu, args.canvas_size, args.cpu_fallback_canvas_size,
            )
            if [record.get("image_path") for record in records] != chunk:
                raise RuntimeError("Incomplete worker records; checkpoint not saved")
            save_json_atomically(checkpoint, records)
            failures = sum(record["status"] != "ok" for record in records)
            print(f"  Saved checkpoint; image errors: {failures}", flush=True)
        all_records.extend(records)

    successes, errors, regions = write_final_tables(output, all_records)
    print(
        f"FINISHED: images={len(paths)}, ok={successes}, errors={errors}, "
        f"text_regions={regions}\nOutput: {output}",
        flush=True,
    )
    if errors:
        print("Review errors.csv; failed images are not counted as no-text images.", flush=True)


if __name__ == "__main__":
    if "--_worker" in sys.argv:
        worker_main()
    else:
        main()
