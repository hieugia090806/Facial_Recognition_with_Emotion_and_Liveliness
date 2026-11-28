"""Attendance cooldown, frame smoothing and the end-to-end evaluation script."""
from datetime import datetime, timedelta

import numpy as np
from PIL import Image

from backend_core.core.attendance import AttendanceLog
from backend_core.core.realtime import CHECKING, FrameSmoother, RealtimeSession
from backend_core.core.schemas import EmotionResult, FaceBox, LivenessResult, MatchResult, Status, VerifyResult

BOX = FaceBox(10, 10, 100, 100)


class Clock:
    def __init__(self):
        self.t = datetime(2026, 11, 26, 8, 0, 0)

    def __call__(self):
        return self.t


def frame(status, ident=None, live=0.95, emotion="happy"):
    """A VerifyResult as the pipeline would return it."""
    if status == Status.NO_FACE:
        return VerifyResult(Status.NO_FACE)
    liveness = LivenessResult(live >= 0.781, live, 0.781)
    if status == Status.SPOOF:
        return VerifyResult(Status.SPOOF, box=BOX, liveness=liveness)
    match = MatchResult(ident is not None, ident, f"Person {ident}" if ident else None, "old member" if ident else None,
                        0.8 if ident else 0.2, 0.5, "cosine")
    probs = {l: (0.7 if l == emotion else 0.05) for l in ["angry", "happy", "neutral", "sad", "surprised", "fearful", "disgusted"]}
    emo = EmotionResult(0, emotion, emotion.title(), 0.7, probs, icon="x")
    return VerifyResult(Status.VERIFIED if ident else Status.NOT_FOUND, box=BOX, liveness=liveness, match=match, emotion=emo)


# ----------------------------------------------------------------------------- attendance
def test_cooldown_blocks_duplicates_and_survives_restart(tmp_path):
    clock = Clock()
    log = AttendanceLog(tmp_path / "attendance_log.csv", cooldown_minutes=30, clock=clock)
    assert log.record("0001", "Alice").logged
    clock.t += timedelta(minutes=10)
    assert not log.record("0001", "Alice").logged          # inside the cooldown
    assert log.record("0002", "Bob").logged                # another person is not blocked
    clock.t += timedelta(minutes=25)
    assert log.record("0001", "Alice").logged              # 35 minutes after the first check-in
    assert [r["ID"] for r in log.rows()] == ["0001", "0002", "0001"]
    again = AttendanceLog(tmp_path / "attendance_log.csv", cooldown_minutes=30, clock=clock)
    assert not again.record("0001", "Alice").logged        # cooldown restored from the file


# ----------------------------------------------------------------------------- smoothing
def test_single_bad_frames_do_not_flip_the_decision():
    sm = FrameSmoother(window=7, min_agree=4)
    seq = [frame(Status.VERIFIED, "0001")] * 3 + [frame(Status.SPOOF, live=0.3)] + [frame(Status.VERIFIED, "0001")] * 3
    results = [sm.add(f) for f in seq]
    assert results[2].status == CHECKING                   # only 3 frames so far
    assert results[3].status == CHECKING                   # 3 matches, one spoof frame: not enough yet
    assert results[-1].status == "VERIFIED" and results[-1].identity_id == "0001"
    assert results[-1].liveness_mean > 0.781               # one spoof frame is outvoted by the mean


def test_mean_liveness_below_threshold_is_spoof():
    sm = FrameSmoother(window=5, min_agree=3)
    for _ in range(5):
        res = sm.add(frame(Status.SPOOF, live=0.2))
    assert res.status == "SPOOF"


def test_no_face_and_not_found_and_emotion_average():
    sm = FrameSmoother(window=5, min_agree=3)
    assert [sm.add(frame(Status.NO_FACE)).status for _ in range(3)][-1] == "NO FACE"
    sm.reset()
    for e in ["happy", "happy", "neutral", "happy"]:
        res = sm.add(frame(Status.NOT_FOUND, emotion=e))
    assert res.status == "NOT FOUND" and res.emotion == "happy" and res.emotion_display == "Happy"


def test_session_logs_attendance_once(tmp_path):
    class FakePipe:
        cfg = {"smoothing": {"window": 5, "min_agree": 3}, "attendance": {"enabled": False}}

        def verify(self, image, bgr=False):
            return frame(Status.VERIFIED, "0007")

    clock = Clock()
    session = RealtimeSession(FakePipe(), attendance=AttendanceLog(tmp_path / "log.csv", 30, clock=clock))
    results = [session.process(None) for _ in range(10)]
    logged = [r.check_in.logged for r in results if r.check_in is not None]
    assert logged.count(True) == 1 and len(session.attendance.rows()) == 1


# ----------------------------------------------------------------------------- evaluation script
def test_evaluate_pipeline_on_a_small_folder(cfg, tmp_path):
    from backend_core.core.pipeline import Pipeline
    from backend_core.scripts.evaluate_pipeline import evaluate
    from backend_core.tests.test_registry_and_pipeline import StubDetector, StubLiveness

    rng = np.random.default_rng(3)
    root = tmp_path / "eval"
    for person in ["alice", "bob"]:
        base = rng.integers(0, 256, (120, 120, 3), dtype=np.uint8)
        (root / "known" / person).mkdir(parents=True)
        for k in range(4):
            Image.fromarray(base).save(root / "known" / person / f"{k}.png")
    (root / "unknown").mkdir()
    Image.fromarray(rng.integers(0, 256, (120, 120, 3), dtype=np.uint8)).save(root / "unknown" / "u.png")

    class StubRecognizer:
        """One-hot embedding from a hash of the image, so each person is a different point."""
        metric, threshold, meta = "cosine", 0.5, {"arch": "stub"}

        def embed(self, faces):
            import hashlib
            out = np.zeros((len(faces), 1024), np.float32)
            for i, f in enumerate(faces):             # md5, not hash(): hash() changes between Python runs
                out[i, int(hashlib.md5(np.ascontiguousarray(f).tobytes()).hexdigest(), 16) % 1024] = 1.0
            return out

        def score(self, q, g):
            from backend_core.core.recognizer import similarity
            return similarity(q, g, "cosine")

        def is_same(self, s):
            return s >= self.threshold

    pipe = Pipeline(cfg, detector=StubDetector(), liveness=StubLiveness(True), recognizer=StubRecognizer())
    df, summary = evaluate(pipe, root, enroll_images=3)
    assert summary["images_per_case"] == {"known": 2, "unknown": 1}
    assert summary["accuracy_per_case"]["known"] == 1.0
    assert summary["accuracy_per_case"]["unknown"] == 1.0
    assert summary["enrolled"] == {"alice": "REGISTERED", "bob": "REGISTERED"}
    assert "latency_s_p95" in summary and len(df) == 3
