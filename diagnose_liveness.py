"""Temporary diagnostic for the liveness model (do not commit).

Part 1: webcam frames scored with several crop margins, plus the full frame.
Part 2 (optional): real and spoof images from LCC-FASD scored with the same model,
        to check that the deployed model still works on its own data.

Run from the repository root with the virtual environment active:
    python diagnose_liveness.py
    python diagnose_liveness.py --lcc "G:/My Drive/Facial_Recognition_with_Emotion_and_Liveliness/Data Processed/Anti-Spoofing"
"""
import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend_core.core.pipeline import Pipeline
from backend_core.core.preprocessing import crop_face

ap = argparse.ArgumentParser()
ap.add_argument("--lcc", help="folder of processed LCC-FASD (contains LCC_FASD_evaluation/real and /spoof)")
ap.add_argument("--frames", type=int, default=10)
args = ap.parse_args()

pipe = Pipeline().warm_up()
live = pipe.liveness
MARGINS = [0.0, 0.25, 0.5, 0.8, 1.2]

# ---------------------------------------------------------------- part 1: webcam
cam = cv2.VideoCapture(0)
rows = []
for i in range(args.frames):
    ok, frame = cam.read()
    if not ok:
        print("cannot read webcam (close the camera in the browser first)")
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face = pipe.detector.detect(rgb)
    if face is None:
        print(i, "no face")
        continue
    crops = [crop_face(face.aligned_frame, face.box, m) for m in MARGINS] + [rgb]
    scores = live.real_scores(crops)
    rows.append(scores)
    print(i, "  ".join(f"m{m}={s:.3f}" for m, s in zip(MARGINS, scores[:-1])), f" full={scores[-1]:.3f}")
    time.sleep(0.3)
cam.release()
if rows:
    mean = np.mean(rows, axis=0)
    print("\nWEBCAM mean P(real) by crop:", "  ".join(f"m{m}={s:.3f}" for m, s in zip(MARGINS, mean[:-1])),
          f" full={mean[-1]:.3f}")

# ---------------------------------------------------------------- part 2: LCC-FASD
if args.lcc:
    root = Path(args.lcc) / "LCC_FASD_evaluation"
    for label in ["real", "spoof"]:
        files = sorted((root / label).glob("*.png"))
        random.Random(0).shuffle(files)
        imgs = [np.asarray(Image.open(f).convert("RGB")) for f in files[:40]]
        if not imgs:
            print(f"no images found in {root / label}")
            continue
        s = live.real_scores(imgs)
        print(f"LCC-FASD {label:5s}: n={len(s)}  mean P(real)={s.mean():.3f}  "
              f"share >= threshold={np.mean(s >= live.threshold):.2f}")
print(f"\nthreshold: {live.threshold:.4f}")
