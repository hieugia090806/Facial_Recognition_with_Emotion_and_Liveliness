"""Shared fixtures: small randomly initialised models saved in the exact formats the team's
training notebooks write, so every loader and the whole pipeline can be tested without the
real weights (which are not stored in Git)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from backend_core.core.architectures import build_backbone, build_emotion_model
from backend_core.core.config import REPO_ROOT, load_config

WEIGHTS = REPO_ROOT / "backend_core" / "weights"


@pytest.fixture(scope="session")
def fake_weights(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("weights")
    torch.manual_seed(0)

    # face recognition: {"model": state_dict, "meta": {...}} as saved by the verification notebook
    fr = root / "face_recognition"; fr.mkdir()
    net = build_backbone("mobilefacenet", 64, 512).eval()
    meta = {"arch": "mobilefacenet", "img_size": 64, "emb_dim": 512, "dropout": 0.0, "num_classes": 10,
            "mean": [0.5, 0.4, 0.35], "std": [0.25, 0.22, 0.21], "model_type": "embedding",
            "similarity": "cosine", "score_threshold": 0.5,
            "clahe": {"apply": True, "clip_limit": 2.0, "tile_grid": [4, 4], "colour_space": "LAB lightness"}}
    torch.save({"model": net.state_dict(), "meta": meta}, fr / "face_embedder_best.pt")
    (fr / "deploy_config.json").write_text(json.dumps(meta))

    # emotion: plain state dict + the real JSON files from weights/emotion_detection
    em = root / "emotion_detection"; em.mkdir()
    torch.save(build_emotion_model("efficientnet_b0", 7).state_dict(), em / "emotion_efficientnet_b0.pt")
    for f in ["model_config.json", "labels.json"]:
        shutil.copy(WEIGHTS / "emotion_detection" / f, em / f)

    # liveness: {"model_state_dict": ..., "optimizer_state_dict": ...} + the real JSON files
    an = root / "anti_spoofing"; an.mkdir()
    from torchvision import models
    r = models.resnet18(weights=None); r.fc = nn.Linear(512, 2)
    torch.save({"model_state_dict": r.state_dict(), "optimizer_state_dict": {}, "epoch": 13}, an / "best.pt")
    for f in ["model_config.json", "threshold.json", "labels.json"]:
        shutil.copy(WEIGHTS / "anti_spoofing" / f, an / f)
    return root


@pytest.fixture()
def cfg(fake_weights, tmp_path) -> dict:
    w = fake_weights
    return load_config(overrides={
        "device": "cpu",
        "paths": {"registry_dir": str(tmp_path / "registry")},
        "liveness": {"weights": str(w / "anti_spoofing/best.pt"), "model_config": str(w / "anti_spoofing/model_config.json"),
                     "threshold_file": str(w / "anti_spoofing/threshold.json"),
                     "labels": str(w / "anti_spoofing/labels.json")},
        "recognition": {"weights": str(w / "face_recognition/face_embedder_best.pt"),
                        "deploy_config": str(w / "face_recognition/deploy_config.json")},
        "emotion": {"weights": str(w / "emotion_detection/emotion_efficientnet_b0.pt"),
                    "model_config": str(w / "emotion_detection/model_config.json"),
                    "labels": str(w / "emotion_detection/labels.json")},
        "logging": {"level": "WARNING"},
    })


@pytest.fixture()
def face_image() -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, (200, 160, 3), dtype=np.uint8)
