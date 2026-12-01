"""Fetch the trained model files listed in ``weights/weights_manifest.json``.

Two sources, tried in order for every file:

1. **Mounted Google Drive** (Colab, or Google Drive for desktop): the file is copied from
   ``<drive root>/Models/<task>/`` (``drive_path``), or from the training run in
   ``Model Outputs/`` (``drive_path_fallback``) if it has not been placed in ``Models/`` yet. This works for every file, including ones that have no
   public link yet, as long as the project folder is in your Drive.
2. **Drive file id** with ``gdown`` (any computer with internet): needs the file to be
   shared as "anyone with the link".

A file whose size already matches the manifest is skipped, so the script can be re-run.

Usage (from the repository root)::

    python -m backend_core.scripts.download_weights                      # auto-detect Drive root
    python -m backend_core.scripts.download_weights --drive-root "G:/My Drive/Facial_Recognition_with_Emotion_and_Liveliness"
    python -m backend_core.scripts.download_weights --slim               # also drop the optimizer state from best.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "backend_core" / "weights" / "weights_manifest.json"
PROJECT = "Facial_Recognition_with_Emotion_and_Liveliness"
CANDIDATE_ROOTS = [Path("/content/drive/MyDrive") / PROJECT, Path("G:/My Drive") / PROJECT,
                   Path.home() / "Google Drive" / "My Drive" / PROJECT, Path.home() / "My Drive" / PROJECT]


def find_drive_root(explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    shortcut = Path("/content/drive/.shortcut-targets-by-id")
    extra = [p for p in shortcut.glob(f"*/{PROJECT}")] if shortcut.exists() else []
    return next((p for p in CANDIDATE_ROOTS + extra if p.exists()), None)


def size_ok(path: Path, expected: int | None) -> bool:
    return path.exists() and (expected is None or path.stat().st_size == expected)


def slim_checkpoint(path: Path, key: str = "model_state_dict") -> None:
    """Keep only the model weights (drops optimizer state: about 112 MB -> 45 MB)."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and key in ck and len(ck) > 1:
        torch.save({key: ck[key], **{k: v for k, v in ck.items() if k in ("epoch", "best_epoch", "threshold")}}, path)
        print(f"    slimmed -> {path.stat().st_size / 1e6:.1f} MB")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive-root", help="path of the project folder in a mounted Google Drive")
    ap.add_argument("--only", choices=["face_recognition", "emotion_detection", "anti_spoofing"], help="one module only")
    ap.add_argument("--optional", action="store_true", help="also fetch optional files (TorchScript copies)")
    ap.add_argument("--slim", action="store_true", help="drop optimizer state from large checkpoints after download")
    args = ap.parse_args(argv)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    root = find_drive_root(args.drive_root)
    print(f"Drive project folder: {root if root else 'not found (gdown will be used where a file id exists)'}")
    missing = []
    for f in manifest["files"]:
        if (args.only and f["module"] != args.only) or (not f["required"] and not args.optional) or f.get("committed"):
            continue
        target = REPO_ROOT / f["target"]
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"- {f['target']}")
        slimmed_before = bool(f.get("slim") and target.exists() and target.stat().st_size < (f.get("bytes") or 0))
        if size_ok(target, f.get("bytes")) or slimmed_before:
            print("    already present" + (" (slimmed)" if slimmed_before else ""))
            continue
        candidates = [root / f[k] for k in ("drive_path", "drive_path_fallback") if root and f.get(k)]
        src = next((c for c in candidates if c.exists()), None)
        if src is not None:
            shutil.copyfile(src, target)
            print(f"    copied from Drive: {src.relative_to(root)} ({target.stat().st_size / 1e6:.1f} MB)")
        elif f.get("drive_file_id"):
            try:
                import gdown
            except ImportError:
                print("    gdown missing: pip install gdown"); missing.append(f["target"]); continue
            gdown.download(id=f["drive_file_id"], output=str(target), quiet=False)
        else:
            print("    NOT AVAILABLE: no Drive copy found and no file id in the manifest")
            missing.append(f["target"]); continue
        if f.get("bytes") and target.exists() and target.stat().st_size != f["bytes"]:
            print(f"    WARNING: size {target.stat().st_size} differs from manifest {f['bytes']} (file updated on Drive?)")
        if args.slim and f.get("slim") and target.exists():
            slim_checkpoint(target)
    if missing:
        print("\nMissing files:\n  " + "\n  ".join(missing))
        return 1
    print("\nAll requested weights are in place.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
