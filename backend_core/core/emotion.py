"""Facial emotion recognition (7 classes) for display on the GUI.

Model: EfficientNet-B0 (Tan and Le 2019) fully fine tuned by the team; best epoch 17 by
validation macro F1 (``weights/emotion_detection/model_config.json``). The emotion is shown
to the user only; it never changes the attendance decision.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .architectures import build_emotion_model, strip_prefix
from .config import resolve_path
from .labels import EmotionClass, LabelError, load_emotion_labels, load_emotion_table
from .preprocessing import preprocess_emotion
from .schemas import EmotionResult


class EmotionRecognizer:
    def __init__(self, weights: str | Path, model_config: str | Path, labels: str | Path,
                 emotions_table: str | Path | None = None, input_size: int = 224, resample: str = "bicubic",
                 apply_clahe: bool = False, device: str = "cpu"):
        self.cfg = json.loads(Path(model_config).read_text(encoding="utf-8"))
        # class id -> label comes only from the model's labels.json; emotions.csv is checked against it
        self.labels, display = load_emotion_labels(labels)
        self.classes: list[EmotionClass] = load_emotion_table(emotions_table, self.labels, display)

        state = torch.load(weights, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model" in state and not any(k.startswith("features.") for k in state):
            state = state["model"]
        self.model = build_emotion_model(self.cfg.get("arch", "efficientnet_b0"), len(self.labels))
        state = strip_prefix(state)
        head = state.get("classifier.1.weight", state.get("classifier.3.weight"))
        if head is not None and head.shape[0] != len(self.labels):
            raise LabelError(f"the model has {head.shape[0]} outputs but labels.json lists {len(self.labels)} emotions")
        self.model.load_state_dict(state, strict=True)
        self.device = device
        self.model.eval().to(device)
        self.input_size = int(self.cfg.get("input_size", input_size))
        self.resample, self.apply_clahe = resample, apply_clahe

    @classmethod
    def from_config(cls, cfg: dict, device: str = "cpu") -> "EmotionRecognizer":
        c = cfg["emotion"]
        return cls(resolve_path(c["weights"]), resolve_path(c["model_config"]), resolve_path(c["labels"]),
                   resolve_path(c.get("emotions_table")), c.get("input_size", 224), c.get("resample", "bicubic"),
                   c.get("apply_clahe", False), device)

    @torch.no_grad()
    def probabilities(self, faces_rgb: list[np.ndarray]) -> np.ndarray:
        x = np.stack([preprocess_emotion(f, self.input_size, self.resample, self.apply_clahe) for f in faces_rgb])
        return torch.softmax(self.model(torch.from_numpy(x).to(self.device)), dim=1).cpu().numpy()

    def label_dictionary(self) -> dict[int, dict]:
        """Class id -> label, display name, description and icon (for the GUI legend)."""
        return {c.class_id: {"label": c.label, "display": c.display, "description": c.description, "icon": c.icon}
                for c in self.classes}

    def predict(self, face_rgb: np.ndarray) -> EmotionResult:
        p = self.probabilities([face_rgb])[0]
        c = self.classes[int(p.argmax())]
        return EmotionResult(class_id=c.class_id, label=c.label, display=c.display, confidence=float(p[c.class_id]),
                             probabilities={l: float(v) for l, v in zip(self.labels, p)},
                             description=c.description, icon=c.icon)
