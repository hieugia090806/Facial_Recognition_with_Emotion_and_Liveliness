"""Temporary diagnostic: measure P(real) from the liveness model on live webcam frames.

Run from the repository root with the virtual environment active:
    python measure_liveness.py
Do not commit this file.
"""
import time

import cv2

from backend_core.core.pipeline import Pipeline

N_FRAMES = 30        # about 6 to 10 seconds of webcam frames
GAP_S = 0.2          # pause between frames

pipe = Pipeline().warm_up()
cam = cv2.VideoCapture(0)
scores = []
for i in range(N_FRAMES):
    ok, frame = cam.read()
    if not ok:
        print("cannot read webcam (close the camera in the browser first)")
        break
    res = pipe.verify(frame, bgr=True)
    if res.liveness is not None:
        scores.append(res.liveness.real_score)
        print(f"{i:2d}  {res.status.value:10s}  P(real) = {res.liveness.real_score:.3f}")
    else:
        print(f"{i:2d}  {res.status.value}")
    time.sleep(GAP_S)
cam.release()

if scores:
    print(f"\nframes with a face: {len(scores)}")
    print(f"min {min(scores):.3f}   mean {sum(scores) / len(scores):.3f}   max {max(scores):.3f}")
    print(f"threshold used now: {pipe.liveness.threshold:.4f}")
