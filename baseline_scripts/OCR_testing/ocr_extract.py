import argparse
import csv
from pathlib import Path

import easyocr
from tqdm import tqdm

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder")
    parser.add_argument("--output", type=Path, default=Path("outputs/ocr"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cpu", action="store_true", help="Disable GPU for OCR")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.input.is_file():
        paths = [args.input]
    elif args.input.is_dir():
        paths = sorted(p for p in args.input.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    else:
        parser.error(f"Input path does not exist: {args.input}")
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("No images found")

    reader = easyocr.Reader(["en"], gpu=not args.cpu)
    args.output.mkdir(parents=True, exist_ok=True)
    total = 0
    failures = 0
    with (args.output / "ocr_results.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["image_path", "text", "confidence", "bounding_box"])
        for path in tqdm(paths, desc="OCR images"):
            try:
                detections = reader.readtext(str(path), detail=1)
                for box, text, confidence in detections:
                    writer.writerow([str(path.resolve()), text, float(confidence), repr(box)])
                    total += 1
            except Exception as exc:
                failures += 1
                print(f"WARNING: {path}: {exc}")
    print(f"Processed {len(paths)} images; text regions: {total}; errors: {failures}")
    print(f"Saved {args.output / 'ocr_results.csv'}")


if __name__ == "__main__":
    main()
