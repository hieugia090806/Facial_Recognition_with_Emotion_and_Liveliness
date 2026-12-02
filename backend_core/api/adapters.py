"""Convert backend results into the JSON the web frontend expects.

The frontend (``frontend_gui/web/src/analysis.ts``) already defines ``AnalysisResult``:
``{kind: "no-face"}`` or ``{kind: "face", face: {bounds}, liveness, identity, expression}``
with ``origin: "model"``. Bounds are normalised to 0..1 in the original (unmirrored) image.
The frontend shows a name only when liveness is ``live`` and identity is ``matched``;
the backend has already applied its own thresholds, so the frontend never re-decides.

Each response also carries ``status`` (the backend Status value, or CHECKING while the
stream is still collecting agreeing frames) and ``details`` with the raw scores, so the
GUI can show numbers and the report can quote them.
"""
from __future__ import annotations

from typing import Optional

from ..core.realtime import CHECKING, StableResult
from ..core.schemas import EmotionResult, FaceBox, Status, VerifyResult


def _bounds(box: Optional[FaceBox], width: int, height: int) -> Optional[dict]:
    if box is None or width <= 0 or height <= 0:
        return None
    x0, y0 = max(0.0, box.x / width), max(0.0, box.y / height)
    x1, y1 = min(1.0, (box.x + box.w) / width), min(1.0, (box.y + box.h) / height)
    return {"x": round(x0, 4), "y": round(y0, 4), "width": round(max(0.0, x1 - x0), 4),
            "height": round(max(0.0, y1 - y0), 4)}


def _score(value: Optional[float], unit: str) -> Optional[dict]:
    if value is None or value != value or value in (float("inf"), float("-inf")):   # NaN or empty registry
        return None
    return {"value": round(float(value), 4), "unit": unit}


def _similarity_unit(metric: str) -> str:
    # cosine similarity in [-1, 1]; for the Euclidean option the score is minus the distance
    return "cosine" if metric == "cosine" else "negative-euclidean"


def _emotion(e: Optional[EmotionResult]) -> Optional[dict]:
    if e is None:
        return None
    return {"class_id": e.class_id, "label": e.label, "display": e.display, "icon": e.icon,
            "confidence": round(e.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in e.probabilities.items()}}


def analysis_from_verify(r: VerifyResult, width: int, height: int) -> dict:
    """``AnalysisResult`` for one frame (``POST /api/verify``)."""
    if r.status == Status.NO_FACE or r.box is None:
        return {"kind": "no-face", "origin": "model"}
    out: dict = {"kind": "face", "origin": "model", "face": {"bounds": _bounds(r.box, width, height)}}
    if r.status == Status.SPOOF and r.box.near_frame_edge(width, height):
        out["face"]["near_frame_edge"] = True
    if r.liveness is not None:
        out["liveness"] = {"status": "live" if r.liveness.is_live else "spoof",
                           "confidence": _score(r.liveness.real_score, "probability")}
    if r.match is not None:                                  # absent for SPOOF: identity is withheld
        sim = _score(r.match.score, _similarity_unit(r.match.metric))
        out["identity"] = ({"status": "matched", "name": r.match.name, "similarity": sim} if r.match.matched
                           else {"status": "unknown", "similarity": sim})
    if r.emotion is not None:
        out["expression"] = {"label": r.emotion.display, "confidence": _score(r.emotion.confidence, "probability")}
    return out


def details_from_verify(r: VerifyResult) -> dict:
    m, l = r.match, r.liveness
    return {
        "identity_id": r.identity_id, "name": r.name, "member_status": m.member_status if m and m.matched else None,
        "match_score": None if m is None else _score(m.score, _similarity_unit(m.metric)),
        "match_threshold": None if m is None else round(m.threshold, 4), "metric": None if m is None else m.metric,
        "liveness_score": None if l is None else round(l.real_score, 4),
        "liveness_threshold": None if l is None else round(l.threshold, 4),
        "emotion": _emotion(r.emotion),
    }


def verify_response(r: VerifyResult, width: int, height: int) -> dict:
    return {"status": r.status.value, "analysis": analysis_from_verify(r, width, height),
            "details": details_from_verify(r), "timings_ms": r.timings_ms,
            "image_size": {"width": width, "height": height}}


def stream_response(s: StableResult, width: int, height: int) -> dict:
    """``AnalysisResult`` for the smoothed webcam decision (``POST /api/stream/{id}/frame``)."""
    raw = s.raw
    box = s.box if s.box is not None else (raw.box if raw is not None else None)
    if s.status == Status.NO_FACE.value or box is None:
        analysis: dict = {"kind": "no-face", "origin": "model"}
    else:
        analysis = {"kind": "face", "origin": "model", "face": {"bounds": _bounds(box, width, height)}}
        if raw and raw.status == Status.SPOOF and raw.box and raw.box.near_frame_edge(width, height):
            analysis["face"]["near_frame_edge"] = True
        if s.status == CHECKING:
            analysis["liveness"] = {"status": "inconclusive"}
        else:
            analysis["liveness"] = {"status": "spoof" if s.status == Status.SPOOF.value else "live",
                                    "confidence": _score(s.liveness_mean, "probability")}
        metric = raw.match.metric if raw is not None and raw.match is not None else "cosine"
        if s.status == Status.VERIFIED.value:
            analysis["identity"] = {"status": "matched", "name": s.name,
                                    "similarity": _score(s.match_score, _similarity_unit(metric))}
        elif s.status == Status.NOT_FOUND.value:
            analysis["identity"] = {"status": "unknown"}
        if s.emotion and s.status != Status.SPOOF.value:
            analysis["expression"] = {"label": s.emotion_display or s.emotion,
                                      "confidence": _score(s.emotion_confidence, "probability")}
    ci = s.check_in
    return {
        "status": s.status, "analysis": analysis,
        "details": {"identity_id": s.identity_id, "name": s.name, "member_status": s.member_status,
                    "match_score": s.match_score, "liveness_mean": s.liveness_mean,
                    "liveness_threshold": s.liveness_threshold, "emotion": s.emotion,
                    "emotion_display": s.emotion_display, "emotion_icon": s.emotion_icon,
                    "emotion_confidence": s.emotion_confidence, "frames": s.frames, "agree": s.agree},
        "check_in": None if ci is None else {
            "logged": ci.logged, "timestamp": ci.timestamp.isoformat(timespec="seconds"),
            "identity_id": ci.identity_id, "name": ci.name,
            "last_check_in": ci.last_check_in.isoformat(timespec="seconds") if ci.last_check_in else None},
        "frame": None if raw is None else {"status": raw.status.value, "timings_ms": raw.timings_ms},
        "image_size": {"width": width, "height": height},
    }
