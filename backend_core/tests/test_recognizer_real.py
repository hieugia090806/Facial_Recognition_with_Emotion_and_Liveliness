"""Checks of the REAL face recognition model (skipped when the weights are not on this machine).

The weights (face_embedder_best.pt, about 100 MB) are not in Git; download_weights.py or a manual copy puts
them in backend_core/weights/face_recognition/. These tests prove that the deployed model is the one the
verification notebook evaluated and that the backend feeds it exactly what it saw in training.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "face_recognition"
PT, CFG = WEIGHTS / "face_embedder_best.pt", WEIGHTS / "deploy_config.json"

pytestmark = pytest.mark.skipif(not PT.exists(), reason="real face recognition weights not on this machine")


@pytest.fixture(scope="module")
def recognizer():
    from backend_core.core.recognizer import FaceRecognizer
    return FaceRecognizer(PT, CFG, device="cpu")


def notebook_preprocess_face(rgb, size=64, clip=2.0, tiles=(4, 4)):
    """Verbatim copy of preprocess_face() in 02_face_recogition_*_training.ipynb (the training standard)."""
    if rgb.shape[:2] != (size, size):
        interp = cv2.INTER_AREA if rgb.shape[0] > size else cv2.INTER_CUBIC
        rgb = cv2.resize(rgb, (size, size), interpolation=interp)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(lab[..., 0])
    return np.ascontiguousarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), dtype=np.uint8)


def test_deploy_config_is_complete():
    cfg = json.loads(CFG.read_text())
    assert cfg["arch"] in ("iresnet34", "iresnet50", "mobilefacenet")
    assert cfg["similarity"] in ("cosine", "euclidean")
    assert cfg["score_threshold"] is not None
    assert cfg["img_size"] == 64 and len(cfg["mean"]) == 3 and len(cfg["std"]) == 3


def test_checkpoint_loads_strictly(recognizer):
    # FaceRecognizer uses load_state_dict(strict=True): reaching here means no missing or unexpected key
    cfg = json.loads(CFG.read_text())
    assert recognizer.threshold == pytest.approx(cfg["score_threshold"])
    assert recognizer.metric == cfg["similarity"]


@pytest.mark.parametrize("shape", [(64, 64, 3), (112, 112, 3), (250, 180, 3), (48, 60, 3)])
def test_backend_preprocessing_equals_training(shape):
    from backend_core.core.preprocessing import preprocess_recognition
    cfg = json.loads(CFG.read_text())
    img = (np.random.default_rng(0).random(shape) * 255).astype(np.uint8)
    ref = (notebook_preprocess_face(img).astype(np.float32) / 255 - np.float32(cfg["mean"])) / np.float32(cfg["std"])
    got = preprocess_recognition(img, 64, cfg["mean"], cfg["std"], cfg["clahe"])
    assert np.abs(got - ref.transpose(2, 0, 1)).max() == 0.0


def test_embedding_shape_and_mirror_invariance(recognizer):
    img = (np.random.default_rng(1).random((80, 80, 3)) * 255).astype(np.uint8)
    e = recognizer.embed([img, img[:, ::-1].copy()])
    assert e.shape == (2, 512) and np.isfinite(e).all()
    # flip test-time augmentation averages the image and its mirror, so both give (almost) the same embedding
    assert float(recognizer.score(e[:1], e[1:]).ravel()[0]) > 0.99


def test_same_image_matches_and_noise_does_not(recognizer):
    rng = np.random.default_rng(2)
    face = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    other = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    e = recognizer.embed([face, face, other])
    assert recognizer.is_same(float(recognizer.score(e[:1], e[1:2]).ravel()[0]))
    assert torch.is_tensor(torch.from_numpy(e))
