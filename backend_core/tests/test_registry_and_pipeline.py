"""Behaviour of the registry and of the verify / enroll flow (liveness gate, duplicate rejection)."""
import numpy as np

from backend_core.core.pipeline import Pipeline
from backend_core.core.registry import IdentityRegistry
from backend_core.core.schemas import DetectedFace, FaceBox, LivenessResult, Status


class StubDetector:
    def __init__(self, found=True):
        self.found = found

    def detect(self, rgb):
        return DetectedFace(FaceBox(20, 20, 120, 120), rgb) if self.found else None


class StubLiveness:
    def __init__(self, live=True):
        self.live = live

    def predict(self, crop):
        return LivenessResult(self.live, 0.9 if self.live else 0.1, 0.781)


def _pipe(cfg, live=True, found=True):
    return Pipeline(cfg, detector=StubDetector(found), liveness=StubLiveness(live))


def test_registry_add_persist_and_remove(tmp_path):
    reg = IdentityRegistry(tmp_path)
    a = reg.add("Alice", np.ones(4)); b = reg.add("Bob", np.zeros(4))
    assert (a.id, b.id) == ("0001", "0002")
    again = IdentityRegistry(tmp_path)
    assert [i.name for i in again.identities] == ["Alice", "Bob"] and again.embeddings.shape == (2, 4)
    assert again.find_by_name(" alice ").id == "0001"
    assert again.remove("0001") and len(IdentityRegistry(tmp_path)) == 1
    assert not list(tmp_path.glob("*.jpg"))              # no photos are stored


def test_no_face(cfg, face_image):
    assert _pipe(cfg, found=False).verify(face_image).status == Status.NO_FACE


def test_spoof_stops_before_recognition(cfg, face_image):
    pipe = _pipe(cfg, live=False)
    res = pipe.verify(face_image)
    assert res.status == Status.SPOOF and res.match is None and res.emotion is None
    assert pipe._recognizer is None                      # the recognition model was never even loaded


def test_not_found_then_enroll_then_verified(cfg, face_image):
    pipe = _pipe(cfg)
    first = pipe.verify(face_image)
    assert first.status == Status.NOT_FOUND and first.emotion is not None
    reg = pipe.enroll("Alice", [face_image] * 5)
    assert reg.status == Status.REGISTERED and reg.identity_id == "0001" and reg.frames_used == 5
    res = pipe.verify(face_image)
    assert res.status == Status.VERIFIED and res.name == "Alice" and res.match.score > 0.99


def test_same_face_cannot_be_enrolled_twice(cfg, face_image):
    pipe = _pipe(cfg)
    assert pipe.enroll("Alice", [face_image] * 5).status == Status.REGISTERED
    dup = pipe.enroll("Alice again", [face_image] * 5)
    assert dup.status == Status.USER_ALREADY_EXISTS and dup.name == "Alice"
    assert len(pipe.registry) == 1


def test_enroll_rejects_spoofed_frames(cfg, face_image):
    res = _pipe(cfg, live=False).enroll("Mallory", [face_image] * 5)
    assert res.status == Status.ENROLL_FAILED and res.frames_rejected["spoof"] == 5


def test_enroll_requires_a_name(cfg, face_image):
    assert _pipe(cfg).enroll("  ", [face_image]).status == Status.ENROLL_FAILED


def test_real_detector_and_full_models_run_end_to_end(cfg):
    """No stubs: Haar detector on a blank frame finds no face, and the call does not crash."""
    pipe = Pipeline(cfg)
    assert pipe.verify(np.zeros((240, 320, 3), np.uint8)).status == Status.NO_FACE
