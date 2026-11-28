"""Enroll "old members" in bulk from a folder with one sub-folder per person.

Expected layout (for example a few identities of the processed Face Recognition data)::

    people/
      n000123/ img1.jpg img2.jpg ...
      n000456/ ...

Dataset images are already tight face crops, so face detection and the liveness check are
skipped by default (``--detect`` enables both). Only embeddings are written to
``registry_data``; no photos are copied.

Usage::

    python -m backend_core.scripts.enroll_from_folder path/to/people --max-images 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from backend_core.core import Pipeline
from backend_core.core.registry import OLD_MEMBER

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder"); ap.add_argument("--config")
    ap.add_argument("--max-images", type=int, default=10, help="images used per person")
    ap.add_argument("--detect", action="store_true", help="run face detection and liveness (camera photos)")
    a = ap.parse_args(argv)

    pipe = Pipeline(a.config)
    people = sorted(p for p in Path(a.folder).iterdir() if p.is_dir())
    added = skipped = 0
    for person in people:
        files = sorted(f for f in person.iterdir() if f.suffix.lower() in IMG_EXTS)[: a.max_images]
        if not files:
            continue
        if pipe.registry.find_by_name(person.name):
            skipped += 1; continue
        images = [np.asarray(Image.open(f).convert("RGB")) for f in files]
        if a.detect:
            res = pipe.enroll(person.name, images, status=OLD_MEMBER)
            ok = res.status.value == "REGISTERED"
        else:
            emb = pipe.recognizer.embed(images).mean(axis=0)
            pipe.registry.add(person.name, emb, status=OLD_MEMBER); ok = True
        added += int(ok)
    print(f"{added} identities enrolled, {skipped} already present, registry size {len(pipe.registry)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
