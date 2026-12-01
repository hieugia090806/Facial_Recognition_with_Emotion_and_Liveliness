"""Liveness (anti-spoofing) check: is the face a live person or a presentation attack?

Model: ResNet-18 trained by the team on LCC-FASD (Timoshenko et al. 2019) with transfer
learning (layer4 and fc fine tuned), see ``weights/anti_spoofing/TRAINING_SUMMARY.md``.
Decision rule (``model_config.json``): live if softmax P(real) >= threshold, where the
threshold (0.7810) minimised the validation ACER (ISO/IEC 30107-3 metrics).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .architectures import build_liveness_model, strip_prefix
from .config import resolve_path
from .labels import LabelError, check_liveness_labels
from .preprocessing import preprocess_liveness
from .schemas import LivenessResult


class LivenessDetector:
    def __init__(self, weights: str | Path, model_config: str | Path, threshold_file: str | Path | None = None,
                 threshold_override: float | None = None, device: str = "cpu", labels: str | Path | None = None,
                 resize_backend: str = "pil"):
        self.cfg = json.loads(Path(model_config).read_text(encoding="utf-8"))
        self.real_index = check_liveness_labels(self.cfg, labels)     # 0 spoof, 1 real, checked across files
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        key = self.cfg.get("weights_key", "model_state_dict")
        state = ckpt[key] if isinstance(ckpt, dict) and key in ckpt else ckpt
        state = strip_prefix(state)
        self.model = build_liveness_model(self.cfg.get("architecture", "resnet18"), int(self.cfg.get("num_classes", 2)), state)
        self.model.load_state_dict(state, strict=True)
        self.device = device
        self.model.eval().to(device)

        thr = self.cfg.get("liveness_threshold", 0.5)
        if threshold_file and Path(threshold_file).exists():
            tj = json.loads(Path(threshold_file).read_text(encoding="utf-8"))
            if "positive_class_index" in tj and int(tj["positive_class_index"]) != self.real_index:
                raise LabelError(f"{threshold_file} applies to class {tj['positive_class_index']}, 'real' is class {self.real_index}")
            thr = tj.get("threshold", thr)
        self.threshold = float(threshold_override if threshold_override is not None else thr)
        norm = self.cfg.get("normalization", {})
        self._prep = dict(processed_size=self.cfg.get("processed_image_size", [256, 256]),
                          input_size=self.cfg.get("model_input_size", [224, 224]),
                          interpolation=self.cfg.get("interpolation", "bilinear"),
                          mean=norm.get("mean", (0.485, 0.456, 0.406)), std=norm.get("std", (0.229, 0.224, 0.225)),
                          resize_backend=resize_backend)

    @classmethod
    def from_config(cls, cfg: dict, device: str = "cpu") -> "LivenessDetector":
        c = cfg["liveness"]
        return cls(resolve_path(c["weights"]), resolve_path(c["model_config"]), resolve_path(c.get("threshold_file")),
                   c.get("threshold_override"), device, resolve_path(c.get("labels")), c.get("resize_backend", "pil"))

    @torch.no_grad()
    def real_scores(self, faces_rgb: list[np.ndarray]) -> np.ndarray:
        """Softmax probability of the class 'real' for each face crop."""
        x = torch.from_numpy(np.stack([preprocess_liveness(f, **self._prep) for f in faces_rgb])).to(self.device)
        return torch.softmax(self.model(x), dim=1)[:, self.real_index].cpu().numpy()

    def predict(self, face_rgb: np.ndarray) -> LivenessResult:
        score = float(self.real_scores([face_rgb])[0])
        return LivenessResult(is_live=score >= self.threshold, real_score=score, threshold=self.threshold)
