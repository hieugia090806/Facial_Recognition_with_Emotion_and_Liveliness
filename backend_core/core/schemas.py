"""Plain data objects passed between modules.

Every module takes and returns these objects (Technical Description, Section 3), so
each module can be tested on its own and the GUI never handles tensors or models.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class Status(str, Enum):
    """Result codes shown by the GUI (Suggested Architecture, Sections 2 to 4)."""
    VERIFIED = "VERIFIED"
    NOT_FOUND = "NOT FOUND"
    SPOOF = "SPOOF"
    NO_FACE = "NO FACE"
    REGISTERED = "REGISTERED"
    USER_ALREADY_EXISTS = "USER ALREADY EXISTS"
    ENROLL_FAILED = "ENROLL FAILED"


@dataclass
class FaceBox:
    """Axis aligned face box in pixel coordinates of the input frame."""
    x: int
    y: int
    w: int
    h: int
    confidence: float = 1.0
    angle: float = 0.0          # in-plane rotation (degrees) applied to level the eyes

    @property
    def area(self) -> int:
        return self.w * self.h

    def near_frame_edge(self, width: int, height: int) -> bool:
        """A framing hint only. Allow for a few pixels of face detector jitter."""
        return (min(self.x, width - self.x - self.w) <= 0.02 * self.w
                or min(self.y, height - self.y - self.h) <= 0.02 * self.h)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


@dataclass
class DetectedFace:
    """A face found in a frame: its box and the aligned RGB frame it refers to."""
    box: FaceBox
    aligned_frame: np.ndarray = field(repr=False)   # RGB uint8, rotated so the eyes are level


@dataclass
class LivenessResult:
    is_live: bool
    real_score: float           # softmax probability of the class "real"
    threshold: float


@dataclass
class EmotionResult:
    class_id: int
    label: str                  # dataset folder name, e.g. "happy"
    display: str                # GUI text, e.g. "Happy"
    confidence: float
    probabilities: dict[str, float]
    description: str = ""
    icon: str = ""


@dataclass
class MatchResult:
    matched: bool
    identity_id: Optional[str]
    name: Optional[str]
    member_status: Optional[str]
    score: float                # cosine similarity, or minus the Euclidean distance
    threshold: float
    metric: str


@dataclass
class VerifyResult:
    status: Status
    box: Optional[FaceBox] = None
    liveness: Optional[LivenessResult] = None
    match: Optional[MatchResult] = None
    emotion: Optional[EmotionResult] = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    # convenience fields for the GUI
    @property
    def identity_id(self) -> Optional[str]:
        return self.match.identity_id if self.match and self.match.matched else None

    @property
    def name(self) -> Optional[str]:
        return self.match.name if self.match and self.match.matched else None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class EnrollResult:
    status: Status
    identity_id: Optional[str] = None
    name: Optional[str] = None
    frames_used: int = 0
    frames_rejected: dict[str, int] = field(default_factory=dict)
    existing_match: Optional[MatchResult] = None
    message: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d
