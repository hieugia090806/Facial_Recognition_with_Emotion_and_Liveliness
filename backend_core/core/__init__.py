"""Backend-Core inference package.

The GUI imports only the public API below (Repository Structure Guide: "GUI talks to
backend only via core/pipeline.py")::

    from backend_core.core import verify, enroll
    result = verify(frame_rgb)          # VerifyResult: status, name, liveness, emotion

For a webcam loop use ``RealtimeSession(Pipeline()).process(frame)``: it smooths the
decision over several frames and writes check-ins to the attendance log.
"""
from .attendance import AttendanceLog
from .pipeline import Pipeline, enroll, get_pipeline, verify
from .realtime import CHECKING, FrameSmoother, RealtimeSession, StableResult
from .schemas import EmotionResult, EnrollResult, FaceBox, LivenessResult, MatchResult, Status, VerifyResult

__all__ = ["Pipeline", "get_pipeline", "verify", "enroll", "RealtimeSession", "FrameSmoother", "StableResult",
           "CHECKING", "AttendanceLog", "Status", "VerifyResult", "EnrollResult",
           "FaceBox", "LivenessResult", "EmotionResult", "MatchResult"]
