"""Extract a dataset zip from Google Drive to fast local disk (Colab ``/content/data``).

Reading tens of thousands of small images directly from a mounted Drive is slow; copying
one zip and extracting it locally is much faster (Technical Description, Section 5). The
extraction runs in parallel threads and is resumable: files that already exist with the
right size are skipped.

Usage::

    python -m backend_core.scripts.extract_dataset "/content/drive/MyDrive/.../cache/raw_emotion_detection.zip" /content/data/emotion
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _extract_one(zip_path: Path, info: zipfile.ZipInfo, out: Path) -> int:
    dst = out / info.filename
    if dst.exists() and dst.stat().st_size == info.file_size:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf, zf.open(info) as src, open(dst, "wb") as fh:
        shutil.copyfileobj(src, fh, 1 << 20)
    return 1


def extract(zip_path: str | Path, out_dir: str | Path, workers: int = 16, copy_first: bool = True) -> int:
    zip_path, out = Path(zip_path), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if copy_first and str(zip_path).startswith("/content/drive"):
        local = out.parent / zip_path.name
        if not (local.exists() and local.stat().st_size == zip_path.stat().st_size):
            print(f"copying {zip_path.name} to local disk ...")
            shutil.copyfile(zip_path, local)
        zip_path = local
    with zipfile.ZipFile(zip_path) as zf:
        members = [i for i in zf.infolist() if not i.is_dir()]
    with ThreadPoolExecutor(workers) as ex:
        written = sum(ex.map(lambda i: _extract_one(zip_path, i, out), members))
    print(f"{len(members):,} files in archive | {written:,} extracted | {len(members) - written:,} already present -> {out}")
    return len(members)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip_path"); ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-copy", action="store_true", help="read the zip in place instead of copying it first")
    a = ap.parse_args(argv)
    extract(a.zip_path, a.out_dir, a.workers, not a.no_copy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
