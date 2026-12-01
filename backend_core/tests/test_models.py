import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from backend_core.core.architectures import build_backbone, build_liveness_model
from backend_core.core.emotion import EmotionRecognizer
from backend_core.core.liveness import LivenessDetector
from backend_core.core.recognizer import FaceRecognizer, similarity


def test_real_config_files_are_consistent():
    """The committed JSON files must agree with each other (labels, threshold, class index)."""
    from backend_core.core.config import REPO_ROOT
    w = REPO_ROOT / "backend_core" / "weights"
    anti = json.loads((w / "anti_spoofing/model_config.json").read_text())
    thr = json.loads((w / "anti_spoofing/threshold.json").read_text())
    assert anti["liveness_threshold"] == thr["threshold"]
    assert anti["class_mapping"]["real"] == anti["real_class_index"] == thr["positive_class_index"]
    emo = json.loads((w / "emotion_detection/labels.json").read_text())
    assert emo["labels"] == ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]


@pytest.mark.parametrize("arch", ["iresnet18", "iresnet34", "mobilefacenet"])
def test_face_backbones_give_512_d_embeddings(arch):
    assert build_backbone(arch, 64, 512).eval()(torch.zeros(2, 3, 64, 64)).shape == (2, 512)


@pytest.mark.parametrize("head", [nn.Linear(512, 2), nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 2)),
                                  nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))])
def test_liveness_head_rebuilt_from_checkpoint(head):
    from torchvision import models
    r = models.resnet18(weights=None); r.fc = head; r.eval()
    m = build_liveness_model("resnet18", 2, r.state_dict()); m.load_state_dict(r.state_dict(), strict=True); m.eval()
    x = torch.randn(1, 3, 224, 224)
    torch.testing.assert_close(m(x), r(x))


def test_liveness_loader(fake_weights, face_image):
    w = fake_weights / "anti_spoofing"
    det = LivenessDetector(w / "best.pt", w / "model_config.json", w / "threshold.json")
    res = det.predict(face_image)
    assert 0.0 <= res.real_score <= 1.0 and res.threshold == pytest.approx(0.7810383439064026)
    assert res.is_live == (res.real_score >= res.threshold)


def test_emotion_loader(fake_weights, face_image):
    w = fake_weights / "emotion_detection"
    emo = EmotionRecognizer(w / "emotion_efficientnet_b0.pt", w / "model_config.json", w / "labels.json")
    res = emo.predict(face_image)
    assert res.label in emo.labels and abs(sum(res.probabilities.values()) - 1) < 1e-4


def test_recognizer_tta_and_threshold(fake_weights, face_image):
    w = fake_weights / "face_recognition"
    rec = FaceRecognizer(w / "face_embedder_best.pt", w / "deploy_config.json")
    e = rec.embed([face_image, face_image[:, ::-1]])
    assert e.shape == (2, 512)
    np.testing.assert_allclose(e[0], e[1], rtol=1e-4, atol=1e-4)   # mirror averaging makes the flip invariant
    assert rec.metric == "cosine" and rec.threshold == 0.5


def test_similarity_definitions():
    a = np.array([[3.0, 4.0]]); g = np.array([[3.0, 4.0], [-3.0, -4.0], [0.0, 0.0]])
    np.testing.assert_allclose(similarity(a, g[:2], "cosine"), [1.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(similarity(a, g, "euclidean"), [0.0, -10.0, -5.0], atol=1e-6)
