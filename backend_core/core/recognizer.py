"""Face recognition as open-set verification: face crop -> embedding -> similarity score.

The embedding network is the backbone exported by
``training/face_recognition/02_face_recogition_verification_data_training.ipynb`` as
``face_embedder_best.pt`` (state dict + metadata) together with ``deploy_config.json``,
which records the winning approach (softmax or triplet), the similarity metric (cosine or
Euclidean) and the decision threshold fitted on validation pairs (Youden's J on the ROC).

Scores follow the training notebook (``pair_scores``): higher means more similar.
* cosine    : cos(a, b) of L2 normalised embeddings, in [-1, 1]
* euclidean : minus the Euclidean distance between the raw embeddings
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .architectures import build_backbone, strip_prefix
from .config import resolve_path
from .preprocessing import preprocess_recognition


def l2_normalise(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(x).astype(np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def similarity(query: np.ndarray, gallery: np.ndarray, metric: str) -> np.ndarray:
    """Score of one query embedding against every row of ``gallery`` (higher = more similar)."""
    q, g = np.atleast_2d(query).astype(np.float32), np.atleast_2d(gallery).astype(np.float32)
    if metric == "cosine":
        return (l2_normalise(g) @ l2_normalise(q)[0]).astype(np.float32)
    if metric == "euclidean":
        return -np.linalg.norm(g - q[0], axis=1).astype(np.float32)
    raise ValueError(f"unknown metric: {metric}")


class FaceRecognizer:
    def __init__(self, weights: str | Path, deploy_config: str | Path | None = None, device: str = "cpu",
                 threshold_override: float | None = None, similarity_override: str | None = None, flip_tta: bool = True):
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        meta = dict(ckpt.get("meta", {}))
        if deploy_config and Path(deploy_config).exists():
            meta.update(json.loads(Path(deploy_config).read_text(encoding="utf-8")))
        self.meta = meta
        self.model = build_backbone(meta["arch"], int(meta.get("img_size", 64)), int(meta.get("emb_dim", 512)),
                                    float(meta.get("dropout", 0.2)))
        self.model.load_state_dict(strip_prefix(ckpt["model"]), strict=True)
        self.device = device
        self.model.eval().to(device)

        self.img_size = int(meta.get("img_size", 64))
        self.mean, self.std = meta["mean"], meta["std"]
        self.clahe = meta.get("clahe", {"apply": True, "clip_limit": 2.0, "tile_grid": [4, 4]})
        self.metric = similarity_override or meta.get("similarity", "cosine")
        thr = meta.get("score_threshold")
        if threshold_override is not None:
            thr = threshold_override
        if thr is None:
            raise ValueError("No verification threshold: deploy_config.json has none and threshold_override is null")
        self.threshold = float(thr)
        self.flip_tta = flip_tta

    @classmethod
    def from_config(cls, cfg: dict, device: str = "cpu") -> "FaceRecognizer":
        c = cfg["recognition"]
        return cls(resolve_path(c["weights"]), resolve_path(c.get("deploy_config")), device,
                   c.get("threshold_override"), c.get("similarity_override"), c.get("flip_tta", True))

    @torch.no_grad()
    def embed(self, faces_rgb: list[np.ndarray]) -> np.ndarray:
        """Raw (un-normalised) embeddings, shape (n, emb_dim); mirror averaged as in training."""
        x = np.stack([preprocess_recognition(f, self.img_size, self.mean, self.std, self.clahe) for f in faces_rgb])
        x = torch.from_numpy(x).to(self.device)
        e = self.model(x).float()
        if self.flip_tta:
            e = (e + self.model(torch.flip(x, dims=[3])).float()) / 2
        return e.cpu().numpy()

    def score(self, query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
        return similarity(query, gallery, self.metric)

    def is_same(self, score: float) -> bool:
        return float(score) >= self.threshold
