"""Check face recognition on the team's own webcam frames and suggest a threshold (temporary, do not commit).

Uses the REAL frames collected for liveness (liveness_webcam_data/<person>/real/*.jpg).
For every person it simulates enrollment (mean embedding of 5 frames, as the pipeline does) and
uses the other frames as queries, then reports:
  * genuine scores  (query vs own enrolled embedding)
  * impostor scores (query vs every other person's enrolled embedding)
  * rank-1 accuracy when everybody is enrolled
  * false accepts at the current threshold (impostor score >= threshold)
  * a suggested threshold between the impostor and genuine distributions

Run from the repository root with the virtual environment active:
    python calibrate_recognition.py
"""
import random
from pathlib import Path

import cv2
import numpy as np

from backend_core.core.pipeline import Pipeline
from backend_core.core.preprocessing import crop_face

REPO = Path(__file__).resolve().parent
DATA = REPO.parent / "liveness_webcam_data"
PER_PERSON = 80          # frames used per person
ENROLL_N = 5             # frames averaged for the enrolled embedding (config enrollment.frames)

pipe = Pipeline()
det, rec = pipe.detector, pipe.recognizer
margin = float(pipe.cfg.get("recognition", {}).get("crop_margin", 0.0))
print(f"metric {rec.metric}, current threshold {rec.threshold:.4f}, crop_margin {margin}")

emb = {}
for pdir in sorted(p for p in DATA.iterdir() if (p / "real").is_dir()):
    files = sorted((pdir / "real").glob("*.jpg"))
    random.Random(0).shuffle(files)
    crops = []
    for f in files[:PER_PERSON]:
        face = det.detect(cv2.imread(str(f)), bgr=True)
        if face is not None:
            crops.append(crop_face(face.aligned_frame, face.box, margin))
    if len(crops) > ENROLL_N + 5:
        emb[pdir.name] = rec.embed(crops)
        print(f"{pdir.name}: {len(crops)} faces")
people = list(emb)
if len(people) < 2:
    raise SystemExit("need at least 2 people with real frames")

gallery = np.stack([emb[p][:ENROLL_N].mean(axis=0) for p in people])        # simulated enrollment
genuine, impostor, correct, total = [], [], 0, 0
all_scores, all_truth = [], []
matrix = np.zeros((len(people), len(people)))
for i, p in enumerate(people):
    q = emb[p][ENROLL_N:]
    s = np.stack([rec.score(x, gallery) for x in q])                         # (n_queries, n_people)
    matrix[i] = s.mean(axis=0)
    all_scores.append(s); all_truth += [i] * len(s)
    genuine += list(s[:, i])
    impostor += list(np.delete(s, i, axis=1).ravel())
    correct += int((s.argmax(axis=1) == i).sum()); total += len(q)
genuine, impostor = np.array(genuine), np.array(impostor)

print("\nMean similarity (row = person in front of the camera, column = enrolled person):")
print(" " * 10 + "".join(f"{p[:8]:>9}" for p in people))
for i, p in enumerate(people):
    print(f"{p[:9]:<10}" + "".join(f"{v:9.3f}" for v in matrix[i]))

thr = rec.threshold
print(f"\nrank-1 accuracy (everyone enrolled): {correct / total:.3f}")
print(f"genuine : mean {genuine.mean():.3f}  min {genuine.min():.3f}  5th pct {np.percentile(genuine, 5):.3f}")
print(f"impostor: mean {impostor.mean():.3f}  max {impostor.max():.3f}  99th pct {np.percentile(impostor, 99):.3f}")
print(f"at current threshold {thr:.4f}: false accepts {np.mean(impostor >= thr):.3f}, "
      f"false rejects {np.mean(genuine < thr):.3f}")

cands = np.unique(np.concatenate([genuine, impostor]))
far = np.array([np.mean(impostor >= t) for t in cands])
frr = np.array([np.mean(genuine < t) for t in cands])
j = int(np.argmax((1 - frr) - far))                                          # Youden's J
zero_far = cands[far == 0]
print(f"\nsuggested threshold (Youden J on team frames): {cands[j]:.4f}  -> FAR {far[j]:.3f}, FRR {frr[j]:.3f}")
if zero_far.size:
    t0 = zero_far.min()
    print(f"lowest threshold with zero false accepts: {t0:.4f}  -> FRR {np.mean(genuine < t0):.3f}")

# ---------------------------------------------------------------- ambiguity margin (everyone enrolled)
S, T = np.concatenate(all_scores), np.array(all_truth)
order = np.sort(S, axis=1)
top1, gap, pred = order[:, -1], order[:, -1] - order[:, -2], S.argmax(axis=1)
print("\nEveryone enrolled, per frame (threshold from config.yaml, varying min_margin):")
print("  margin   correct   WRONG person   rejected (Unknown)")
for m in [0.0, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]:
    acc = (top1 >= thr) & (gap >= m)
    print(f"  {m:5.2f}    {np.mean(acc & (pred == T)):6.3f}     {np.mean(acc & (pred != T)):6.3f}         {np.mean(~acc):6.3f}")

# ---------------------------------------------------------------- duplicate check at enrollment
# two independent 5-frame averages of the same person vs of two different people
same, diff = [], []
for i, p in enumerate(people):
    a = emb[p][:ENROLL_N].mean(axis=0)
    b = emb[p][ENROLL_N:2 * ENROLL_N].mean(axis=0)
    same.append(float(rec.score(b, a[None])[0]))
    for j, p2 in enumerate(people):
        if j > i:
            diff.append((p, p2, float(rec.score(emb[p2][:ENROLL_N].mean(axis=0), a[None])[0])))
print("\nEnrollment average vs enrollment average:")
print("  same person     :", ", ".join(f"{p} {v:.3f}" for p, v in zip(people, same)))
print("  different people:", ", ".join(f"{a}/{b} {v:.3f}" for a, b, v in sorted(diff, key=lambda t: -t[2])[:5]))
