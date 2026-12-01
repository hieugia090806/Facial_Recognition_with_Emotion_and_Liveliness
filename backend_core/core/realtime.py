"""Stable decisions for a live webcam stream.

``Pipeline.verify`` decides on one frame. On a webcam that makes the answer flicker: a
blink, motion blur or a head turn can flip one frame from VERIFIED to SPOOF or NOT FOUND.
``RealtimeSession`` keeps the last ``window`` results and only reports a decision that
at least ``min_agree`` of them support (temporal majority voting):

* liveness: the mean P(real) over the window is compared with the liveness threshold,
  so one bad frame cannot pass or block a person on its own;
* identity: majority vote of the matched identity over the live frames;
* emotion: the mean of the class probabilities over the window, then the top class.

When the stable decision is VERIFIED, the check-in is written to the attendance log
(with its cooldown). Until enough frames agree, the status is CHECKING and the GUI keeps
showing the last stable result.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .attendance import AttendanceLog, CheckIn
from .schemas import FaceBox, Status, VerifyResult

CHECKING = "CHECKING"


@dataclass
class StableResult:
    status: str                         # a Status value, or "CHECKING" while frames disagree
    box: Optional[FaceBox] = None       # box of the latest frame, for drawing
    identity_id: Optional[str] = None
    name: Optional[str] = None
    member_status: Optional[str] = None
    match_score: Optional[float] = None
    liveness_mean: Optional[float] = None
    liveness_threshold: Optional[float] = None
    emotion: Optional[str] = None
    emotion_display: Optional[str] = None
    emotion_icon: str = ""
    emotion_confidence: Optional[float] = None
    frames: int = 0
    agree: int = 0
    check_in: Optional[CheckIn] = None
    raw: Optional[VerifyResult] = field(default=None, repr=False)


class FrameSmoother:
    def __init__(self, window: int = 7, min_agree: int = 4):
        if not 1 <= min_agree <= window:
            raise ValueError("need 1 <= min_agree <= window")
        self.window, self.min_agree = int(window), int(min_agree)
        self.buf: deque[VerifyResult] = deque(maxlen=self.window)

    def reset(self) -> None:
        self.buf.clear()

    def add(self, r: VerifyResult) -> StableResult:
        self.buf.append(r)
        return self.decide()

    def decide(self) -> StableResult:
        rs = list(self.buf)
        latest = rs[-1] if rs else None
        out = StableResult(CHECKING, box=latest.box if latest else None, frames=len(rs), raw=latest)
        if not rs:
            return out
        faces = [r for r in rs if r.status != Status.NO_FACE]
        if len(rs) - len(faces) >= self.min_agree:
            out.status, out.agree = Status.NO_FACE.value, len(rs) - len(faces)
            return out
        if len(faces) < self.min_agree:
            return out

        lives = [r.liveness for r in faces if r.liveness is not None]
        if lives:
            out.liveness_mean = float(np.mean([l.real_score for l in lives]))
            out.liveness_threshold = lives[-1].threshold
            if out.liveness_mean < out.liveness_threshold:
                out.status, out.agree = Status.SPOOF.value, sum(not l.is_live for l in lives)
                return out

        live = [r for r in faces if r.match is not None]          # frames that reached recognition
        if len(live) < self.min_agree:
            return out
        votes = Counter(r.match.identity_id if r.match.matched else None for r in live)
        top, n = votes.most_common(1)[0]
        if n < self.min_agree:
            return out
        out.agree = n
        if top is None:
            out.status = Status.NOT_FOUND.value
        else:
            hits = [r for r in live if r.match.matched and r.match.identity_id == top]
            out.status, out.identity_id = Status.VERIFIED.value, top
            out.name, out.member_status = hits[-1].match.name, hits[-1].match.member_status
            out.match_score = float(np.mean([r.match.score for r in hits]))

        emos = [r.emotion for r in live if r.emotion is not None]
        if emos:
            labels = list(emos[-1].probabilities)
            mean_p = np.mean([[e.probabilities[l] for l in labels] for e in emos], axis=0)
            k = int(mean_p.argmax())
            same = [e for e in emos if e.label == labels[k]]       # display name and icon come from a frame with that label
            out.emotion, out.emotion_confidence = labels[k], float(mean_p[k])
            out.emotion_display = same[-1].display if same else labels[k].title()
            out.emotion_icon = same[-1].icon if same else ""
        return out


class RealtimeSession:
    """Wraps a Pipeline for a webcam loop: smoothing plus attendance logging."""

    def __init__(self, pipeline, window: int | None = None, min_agree: int | None = None,
                 attendance: AttendanceLog | None = None):
        sm = pipeline.cfg.get("smoothing", {})
        self.pipeline = pipeline
        self.smoother = FrameSmoother(window or sm.get("window", 7), min_agree or sm.get("min_agree", 4))
        if attendance is None and pipeline.cfg.get("attendance", {}).get("enabled", True):
            attendance = AttendanceLog.from_config(pipeline.cfg)
        self.attendance = attendance
        self.last_stable: Optional[StableResult] = None

    def process(self, frame, bgr: bool = False) -> StableResult:
        res = self.smoother.add(self.pipeline.verify(frame, bgr=bgr))
        if res.status == Status.VERIFIED.value and self.attendance is not None:
            res.check_in = self.attendance.record(res.identity_id, res.name or "", res.member_status or "",
                                                  res.liveness_mean, res.emotion or "", res.emotion_confidence,
                                                  res.match_score)
        if res.status != CHECKING:
            self.last_stable = res
        return res
