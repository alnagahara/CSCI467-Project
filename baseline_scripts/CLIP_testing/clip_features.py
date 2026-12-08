import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_paths(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(source)
    paths = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported images found under {source}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder")
    parser.add_argument("--output", type=Path, default=Path("outputs/clip"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")

    paths = image_paths(args.input)
    if args.limit:
        paths = paths[: args.limit]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}; images: {len(paths)}")
    processor = CLIPProcessor.from_pretrained(args.model)
    model = CLIPModel.from_pretrained(args.model).to(device).eval()

    vectors: list[np.ndarray] = []
    successful: list[str] = []
    errors: list[tuple[str, str]] = []
    for start in tqdm(range(0, len(paths), args.batch_size), desc="CLIP batches"):
        batch_paths = paths[start : start + args.batch_size]
        images = []
        valid = []
        for path in batch_paths:
            try:
                with Image.open(path) as opened:
                    images.append(opened.convert("RGB"))
                valid.append(path)
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                errors.append((str(path), str(exc)))
        if not valid:
            continue
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.inference_mode():
            
            features = model.get_image_features(pixel_values=inputs["pixel_values"])
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
            features = torch.nn.functional.normalize(features.float(), dim=-1)
        vectors.append(features.cpu().numpy())
        successful.extend(str(p.resolve()) for p in valid)

    args.output.mkdir(parents=True, exist_ok=True)
    if not vectors:
        raise RuntimeError("No readable images; nothing saved")
    matrix = np.concatenate(vectors, axis=0)
    np.save(args.output / "features.npy", matrix)
    with (args.output / "image_paths.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "image_path"])
        writer.writerows((i, path) for i, path in enumerate(successful))
    with (args.output / "errors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "error"])
        writer.writerows(errors)
    print(f"Saved embeddings {matrix.shape} in {args.output}")
    print(f"Skipped unreadable images: {len(errors)}")


if __name__ == "__main__":
    main()
