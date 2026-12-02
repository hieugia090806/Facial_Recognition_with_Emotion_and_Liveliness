"""Collect webcam frames for fine tuning the liveness model (temporary tool, do not commit).

Run from the repository root with the virtual environment active:
    python collect_liveness_frames.py --name Hieu

Keys (press once to START, press again to STOP):
    R  record REAL frames         (live face in front of the webcam)
    P  record SPOOF_PHONE frames  (photo or video of the same person on a phone screen)
    I  record SPOOF_PRINT frames  (printed photo of the same person)
    Q  quit

Frames are saved as full webcam frames (JPEG, quality 95) at about 5 per second, only when
exactly one face is visible. They go OUTSIDE the git repository:
    <parent of repo>/liveness_webcam_data/<name>/{real,spoof_phone,spoof_print}/
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2

from backend_core.core.pipeline import Pipeline

REPO = Path(__file__).resolve().parent
DEFAULT_OUT = REPO.parent / "liveness_webcam_data"      # outside the repo, so it is never committed
CLASSES = {ord("r"): "real", ord("p"): "spoof_phone", ord("i"): "spoof_print"}
COLOURS = {"real": (80, 200, 120), "spoof_phone": (60, 60, 230), "spoof_print": (0, 140, 255)}
SAVE_EVERY_S = 0.2                                        # about 5 frames per second
TARGET = {"real": 200, "spoof_phone": 100, "spoof_print": 100}

ap = argparse.ArgumentParser()
ap.add_argument("--name", help="person's name, used as folder name")
ap.add_argument("--camera", type=int, default=0)
ap.add_argument("--out", default=str(DEFAULT_OUT))
args = ap.parse_args()
name = (args.name or input("Person's name: ")).strip().replace(" ", "_")
assert name, "a name is required"

person_dir = Path(args.out) / name
for c in CLASSES.values():
    (person_dir / c).mkdir(parents=True, exist_ok=True)
manifest = Path(args.out) / "manifest.csv"
new_manifest = not manifest.exists()
mf = open(manifest, "a", newline="", encoding="utf-8")
writer = csv.writer(mf)
if new_manifest:
    writer.writerow(["person", "label", "path", "timestamp", "face_x", "face_y", "face_w", "face_h"])

counts = {c: len(list((person_dir / c).glob("*.jpg"))) for c in CLASSES.values()}
detector = Pipeline().detector                            # only the face detector is loaded

cam = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
if not cam.isOpened():
    cam = cv2.VideoCapture(args.camera)
if not cam.isOpened():
    raise SystemExit("cannot open webcam (close the browser tab or other apps using it)")

recording, last_save, msg = None, 0.0, ""
print(f"Saving to {person_dir}\nR = real, P = spoof phone, I = spoof print (press again to stop), Q = quit")
while True:
    ok, frame = cam.read()
    if not ok:
        print("cannot read webcam"); break
    faces = detector.detect_all(frame, bgr=True)
    view = frame.copy()
    for box, _ in faces:
        cv2.rectangle(view, (box.x, box.y), (box.x + box.w, box.y + box.h), (255, 255, 255), 2)

    now = time.time()
    if recording:
        if len(faces) == 1 and now - last_save >= SAVE_EVERY_S:
            box = faces[0][0]
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = person_dir / recording / f"{name}_{recording}_{stamp}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])     # the raw frame, not the preview
            writer.writerow([name, recording, path.relative_to(Path(args.out)).as_posix(), stamp,
                             box.x, box.y, box.w, box.h])
            counts[recording] += 1
            last_save, msg = now, ""
        elif len(faces) != 1:
            msg = "need exactly ONE face" if faces else "no face found"

    # overlay
    h = view.shape[0]
    status = f"RECORDING {recording.upper()}" if recording else "PAUSED  (R real / P phone / I print / Q quit)"
    cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                COLOURS.get(recording, (255, 255, 255)), 2)
    for i, c in enumerate(CLASSES.values()):
        done = "  OK" if counts[c] >= TARGET[c] else ""
        cv2.putText(view, f"{c}: {counts[c]} / {TARGET[c]}{done}", (10, h - 70 + 25 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOURS[c], 2)
    if msg:
        cv2.putText(view, msg, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow(f"Liveness capture: {name}", view)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        break
    key = ord(chr(key).lower()) if 65 <= key <= 90 else key
    if key in CLASSES:
        recording = None if recording == CLASSES[key] else CLASSES[key]
        mf.flush()

cam.release()
cv2.destroyAllWindows()
mf.close()
print(f"\n{name}: " + ", ".join(f"{c} {counts[c]}" for c in CLASSES.values()))
print(f"Saved under {person_dir}")
