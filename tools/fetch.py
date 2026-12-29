"""Verify local UCI archives by default. Network requests require --download."""

from pathlib import Path
from urllib.request import urlopen
import argparse, hashlib, json, tempfile, zipfile

ROOT = Path(__file__).resolve().parents[1]


def check(path, row):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if path.stat().st_size != row["bytes"] or digest != row["sha256"]:
        raise ValueError(
            f"UCI {row['id']} archive changed. Observed SHA-256 {digest}. Check {row['landing']}"
        )
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError(f"Damaged ZIP for UCI {row['id']}")


def obtain(target, row):
    # Validate before writing to the final filename. Keep any existing archive.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with urlopen(row["download"], timeout=90) as response, tmp.open("wb") as out:
            size = 0
            while block := response.read(1 << 20):
                size += len(block)
                if size > row["bytes"]:
                    raise ValueError("Archive size exceeds the recorded size")
                out.write(block)
        check(tmp, row)
        with tmp.open("rb") as src, target.open("xb") as out:
            while block := src.read(1 << 20):
                out.write(block)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    for row in json.loads((ROOT / "data/sources.json").read_text(encoding="utf-8")):
        path = args.data / row["file"]
        if not path.exists() and args.download:
            path.parent.mkdir(parents=True, exist_ok=True)
            obtain(path, row)
        if not path.is_file():
            raise SystemExit(
                f"Missing {path.name}. Use --download or obtain it from {row['landing']}"
            )
        check(path, row)
        print("verified", row["file"], row["sha256"])
