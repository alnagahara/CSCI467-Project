import argparse
import shutil
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def unpack(archive: Path, destination: Path) -> None:
    
    if destination.exists():
        print(f"SKIP (destination exists): {destination}")
        return
    destination.mkdir(parents=True)
    base = destination.resolve()
    try:
        with tarfile.open(archive, mode="r:gz") as tar:
            members = tar.getmembers()
            for member in members:
                target = (base / member.name).resolve()
                if not target.is_relative_to(base):
                    raise ValueError(f"Unsafe archive path: {member.name}")
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsupported archive entry: {member.name}")
            for member in members:
                target = base / member.name
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                if source is None:
                    raise RuntimeError(f"Cannot read {member.name}")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
        print(f"Extracted: {archive.name} -> {destination}")
    except Exception:
        print(f"Extraction stopped. Check partial directory: {destination}")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tars", type=Path, default=ROOT / "datasets" / "tars")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "extracted")
    args = parser.parse_args()
    archives = sorted(args.tars.glob("*.tar.gz"))
    if not archives:
        parser.error(f"No .tar.gz archives found in {args.tars}")
    for archive in archives:
        name = archive.name.removesuffix(".tar.gz")
        unpack(archive, args.output / name)


if __name__ == "__main__":
    main()
