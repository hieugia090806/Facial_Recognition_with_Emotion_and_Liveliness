"""Face detection and eye based alignment.

Two pre-trained OpenCV detectors are supported (``detector.backend`` in ``config.yaml``):

* ``yunet`` (default): YuNet, a light CNN face detector from the OpenCV model zoo
  (Wu et al. 2023), run with ``cv2.FaceDetectorYN``. It returns five landmarks, which give
  the two eye centres used for alignment. Model file: ``weights/face_detection/``.
* ``haar``: the frontal face Haar cascade (Viola and Jones 2001). It needs OpenCV 4.x,
  because OpenCV 5 no longer ships the cascade files. Eyes come from a second cascade.

``auto`` picks YuNet when its model file exists and falls back to Haar otherwise.

Detection is a fixed utility step and may be pre-trained: the models that the brief
requires the team to train (recognition, liveness, emotion) all run on the crop this
module returns. Alignment rotates the frame about the face centre so the eyes are level,
which reduces in-plane pose variation before the embedding is computed.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .config import resolve_path
from .preprocessing import to_rgb_uint8
from .schemas import DetectedFace, FaceBox


class FaceDetector:
    def __init__(self, backend: str = "auto", model_path: str | Path | None = None, score_threshold: float = 0.8,
                 scale_factor: float = 1.1, min_neighbors: int = 5, min_face_size: int = 60, align_eyes: bool = True,
                 max_side: int = 640):
        self.min_face_size, self.align_eyes, self.max_side = int(min_face_size), align_eyes, int(max_side)
        self.scale_factor, self.min_neighbors = scale_factor, min_neighbors
        model_ok = model_path is not None and Path(model_path).exists() and hasattr(cv2, "FaceDetectorYN")
        if backend == "auto":
            backend = "yunet" if model_ok else "haar"
        self.backend = backend
        if backend == "yunet":
            if not model_ok:
                raise FileNotFoundError(f"YuNet model not found at {model_path}: run scripts/download_weights.py "
                                        "or set detector.backend to haar (OpenCV 4.x)")
            self.yunet = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), float(score_threshold), 0.3, 5000)
        elif backend == "haar":
            if not hasattr(cv2, "CascadeClassifier") or not getattr(cv2, "data", None):
                raise RuntimeError("Haar cascades need OpenCV 4.x; use detector.backend: yunet with OpenCV 5")
            root = cv2.data.haarcascades
            self.face = cv2.CascadeClassifier(root + "haarcascade_frontalface_default.xml")
            self.eyes = cv2.CascadeClassifier(root + "haarcascade_eye_tree_eyeglasses.xml")
            if self.face.empty():
                raise RuntimeError("Haar cascade file not found in this OpenCV build; use detector.backend: yunet")
        else:
            raise ValueError(f"unknown detector backend: {backend}")

    @classmethod
    def from_config(cls, cfg: dict) -> "FaceDetector":
        d = cfg.get("detector", {})
        return cls(d.get("backend", "auto"), resolve_path(d.get("model_path")), d.get("score_threshold", 0.8),
                   d.get("scale_factor", 1.1), d.get("min_neighbors", 5), d.get("min_face_size", 60), d.get("align_eyes", True),
                   d.get("max_side", 640))

    # ------------------------------------------------------------------ public
    def detect_all(self, frame, bgr: bool = False) -> List[tuple[FaceBox, Optional[tuple]]]:
        """All faces as (box, (left_eye, right_eye) or None), largest first."""
        rgb = to_rgb_uint8(frame, bgr=bgr)
        out = self._yunet(rgb) if self.backend == "yunet" else self._haar(rgb)
        out = [(b, e) for b, e in out if min(b.w, b.h) >= self.min_face_size]
        return sorted(out, key=lambda be: be[0].area, reverse=True)

    def detect(self, frame, bgr: bool = False) -> Optional[DetectedFace]:
        """The subject's face (the largest one), aligned. ``None`` when no face is found."""
        rgb = to_rgb_uint8(frame, bgr=bgr)
        faces = self.detect_all(rgb)
        if not faces:
            return None
        box, eyes = faces[0]
        if self.align_eyes and eyes is not None:
            (lx, ly), (rx, ry) = eyes
            angle = math.degrees(math.atan2(ry - ly, rx - lx))
            if 1.0 < abs(angle) <= 30.0:                  # larger angles are usually wrong landmarks
                cx, cy = box.x + box.w / 2.0, box.y + box.h / 2.0
                rot = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
                rgb = cv2.warpAffine(rgb, rot, (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
                box.angle = float(angle)
        return DetectedFace(box=box, aligned_frame=rgb)

    # ------------------------------------------------------------------ backends
    def _yunet(self, rgb: np.ndarray):
        # YuNet anchors suit faces up to a few hundred pixels, so very large frames (or close-up
        # faces) are detected on a copy whose longer side is at most max_side, then scaled back.
        h, w = rgb.shape[:2]
        k = min(1.0, self.max_side / float(max(h, w)))
        small = cv2.resize(rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else rgb
        self.yunet.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.yunet.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        results = []
        for f in (faces if faces is not None else []):
            f = f.copy(); f[:14] /= k
            x, y, bw, bh = (int(round(v)) for v in f[:4])
            x, y = max(0, x), max(0, y)
            bw, bh = min(bw, w - x), min(bh, h - y)
            if bw <= 0 or bh <= 0:
                continue
            eyes = sorted([(float(f[4]), float(f[5])), (float(f[6]), float(f[7]))])   # left-most first
            results.append((FaceBox(x, y, bw, bh, confidence=float(f[-1])), tuple(eyes)))
        return results

    def _haar(self, rgb: np.ndarray):
        grey = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        found = self.face.detectMultiScale(grey, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors,
                                           minSize=(self.min_face_size, self.min_face_size))
        return [(FaceBox(int(x), int(y), int(w), int(h)), self._haar_eyes(grey, x, y, w, h))
                for (x, y, w, h) in (found if len(found) else [])]

    def _haar_eyes(self, grey, x, y, w, h):
        if self.eyes.empty():
            return None
        upper = grey[y: y + h // 2, x: x + w]
        m = max(8, w // 10)
        eyes = self.eyes.detectMultiScale(upper, scaleFactor=1.1, minNeighbors=5, minSize=(m, m))
        if len(eyes) < 2:
            return None
        eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
        pts = sorted((x + ex + ew / 2.0, y + ey + eh / 2.0) for ex, ey, ew, eh in eyes)
        return tuple(pts) if pts[1][0] - pts[0][0] >= 0.2 * w else None
