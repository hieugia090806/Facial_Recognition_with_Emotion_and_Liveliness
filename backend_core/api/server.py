"""HTTP API between the web frontend and Backend-Core (FastAPI).

Run from the repository root::

    python -m backend_core.api                       # http://127.0.0.1:8000, docs at /docs
    python -m backend_core.api --host 0.0.0.0 --port 8000

Endpoints (all JSON; images are sent as multipart form files and are never stored):

=========  ==============================  ===========================================================
GET        /api/health                     models loaded, thresholds, number of enrolled people
GET        /api/config                     smoothing, enrolment and attendance settings for the GUI
GET        /api/emotions                   class id -> label, display name, description, icon
POST       /api/verify                     one image -> status + AnalysisResult (no attendance)
POST       /api/stream/{session}/frame     one webcam frame -> smoothed decision + attendance check-in
DELETE     /api/stream/{session}           forget a webcam session (e.g. when the camera stops)
POST       /api/enroll                     name + several images -> REGISTERED / USER ALREADY EXISTS / ENROLL FAILED
GET        /api/identities                 enrolled people with their number of check-ins and last check-in
DELETE     /api/identities/{id}            remove a person (their embedding is deleted)
GET        /api/attendance                 check-ins, newest first (filters: date, identity_id, limit)
=========  ==============================  ===========================================================

The models are not thread safe for concurrent use, so every inference runs under one lock;
FastAPI runs the (synchronous) handlers in a thread pool, so the server stays responsive.
"""
from __future__ import annotations

import io
import threading
from contextlib import asynccontextmanager
import time
from collections import Counter
from typing import Optional

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ..core.attendance import AttendanceLog
from ..core.config import load_config
from ..core.pipeline import Pipeline
from ..core.realtime import RealtimeSession
from .adapters import stream_response, verify_response

try:
    from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
except ImportError as exc:                                   # pragma: no cover
    raise ImportError("The API needs: pip install fastapi uvicorn python-multipart") from exc

DEFAULT_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173", "http://127.0.0.1:4173"]


def decode_image(data: bytes, max_bytes: int) -> np.ndarray:
    """Bytes of a JPEG / PNG / WebP file -> RGB uint8 array (EXIF orientation applied)."""
    if not data:
        raise HTTPException(400, "empty image")
    if len(data) > max_bytes:
        raise HTTPException(413, f"image larger than {max_bytes // (1024 * 1024)} MB")
    try:
        with Image.open(io.BytesIO(data)) as img:
            return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, f"not a readable image ({type(exc).__name__})") from exc


class _Sessions:
    """One RealtimeSession (frame smoother) per open webcam, all sharing one attendance log."""

    def __init__(self, pipe: Pipeline, attendance: Optional[AttendanceLog], ttl_s: float, max_sessions: int):
        self.pipe, self.attendance, self.ttl, self.max = pipe, attendance, ttl_s, max_sessions
        self._s: dict[str, tuple[RealtimeSession, float]] = {}

    def get(self, sid: str) -> RealtimeSession:
        now = time.monotonic()
        for k in [k for k, (_, t) in self._s.items() if now - t > self.ttl]:   # drop idle sessions
            del self._s[k]
        if sid not in self._s:
            if len(self._s) >= self.max:
                oldest = min(self._s, key=lambda k: self._s[k][1])
                del self._s[oldest]
            self._s[sid] = (RealtimeSession(self.pipe, attendance=self.attendance), now)
        session = self._s[sid][0]
        self._s[sid] = (session, now)
        return session

    def drop(self, sid: str) -> bool:
        return self._s.pop(sid, None) is not None

    def __len__(self) -> int:
        return len(self._s)


def create_app(pipeline: Optional[Pipeline] = None, config: dict | str | None = None, warm_up: bool = True) -> "FastAPI":
    pipe = pipeline or Pipeline(config if isinstance(config, dict) else load_config(config))
    cfg = pipe.cfg
    api_cfg = cfg.get("api", {})
    max_bytes = int(api_cfg.get("max_image_mb", 10)) * 1024 * 1024
    max_enroll = int(api_cfg.get("max_enroll_images", 10))
    att_cfg = cfg.get("attendance", {})
    attendance = AttendanceLog.from_config(cfg) if att_cfg.get("enabled", True) else None
    sessions = _Sessions(pipe, attendance, float(api_cfg.get("session_ttl_minutes", 10)) * 60,
                         int(api_cfg.get("max_sessions", 16)))
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app):
        if warm_up:                                              # load the models before the first frame arrives
            with lock:
                pipe.warm_up()
        yield

    app = FastAPI(title="Facial Recognition with Emotion & Liveness: Backend-Core API", version="1.0.0",
                  description="COS30082 attendance system: liveness gate, face verification, emotion display.",
                  lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=api_cfg.get("cors_origins", DEFAULT_ORIGINS),
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])
    app.state.pipeline, app.state.sessions, app.state.attendance = pipe, sessions, attendance

    # ------------------------------------------------------------------ status
    @app.get("/api/health")
    def health() -> dict:
        loaded = {"detector": pipe._detector is not None, "liveness": pipe._liveness is not None,
                  "recognition": pipe._recognizer is not None, "emotion": pipe._emotion is not None}
        out = {"status": "ok", "models_loaded": loaded, "device": str(pipe.device),
               "identities": len(pipe.registry), "active_sessions": len(sessions)}
        if pipe._recognizer is not None:
            out["recognition"] = {"arch": getattr(pipe._recognizer, "meta", {}).get("arch"), "metric": pipe._recognizer.metric,
                                  "threshold": pipe._recognizer.threshold}
        if pipe._liveness is not None:
            out["liveness"] = {"threshold": getattr(pipe._liveness, "threshold", None)}
        return out

    @app.get("/api/config")
    def gui_config() -> dict:
        en, sm = cfg.get("enrollment", {}), cfg.get("smoothing", {})
        return {"enrollment": {"frames": en.get("frames", 5), "min_live_frames": en.get("min_live_frames", 4)},
                "smoothing": {"window": sm.get("window", 7), "min_agree": sm.get("min_agree", 4)},
                "attendance": {"enabled": attendance is not None, "cooldown_minutes": att_cfg.get("cooldown_minutes", 30)},
                "limits": {"max_image_mb": max_bytes // (1024 * 1024), "max_enroll_images": max_enroll},
                "suggested_frame_interval_ms": api_cfg.get("frame_interval_ms", 300)}

    @app.get("/api/emotions")
    def emotions() -> list[dict]:
        if pipe.emotion is None:
            return []
        return [{"class_id": k, **v} for k, v in sorted(pipe.emotion.label_dictionary().items())]

    # ------------------------------------------------------------------ recognition
    @app.post("/api/verify")
    def verify(image: UploadFile = File(..., description="JPEG, PNG or WebP")) -> dict:
        rgb = decode_image(image.file.read(), max_bytes)
        with lock:
            res = pipe.verify(rgb)
        return verify_response(res, rgb.shape[1], rgb.shape[0])

    @app.post("/api/stream/{session_id}/frame")
    def stream_frame(session_id: str, image: UploadFile = File(...)) -> dict:
        if not 1 <= len(session_id) <= 64:
            raise HTTPException(400, "session id must have 1 to 64 characters")
        rgb = decode_image(image.file.read(), max_bytes)
        with lock:
            res = sessions.get(session_id).process(rgb)
        return stream_response(res, rgb.shape[1], rgb.shape[0])

    @app.delete("/api/stream/{session_id}")
    def stream_close(session_id: str) -> dict:
        with lock:
            return {"closed": sessions.drop(session_id)}

    # ------------------------------------------------------------------ enrolment and admin
    @app.post("/api/enroll/check-frame")
    def check_frame(image: UploadFile = File(...)) -> dict:
        rgb = decode_image(image.file.read(), max_bytes)
        with lock:
            _, reason = pipe.check_enrollment_frame(rgb)
        return {"reason": reason}

    @app.post("/api/enroll")
    def enroll(name: str = Form(..., min_length=1, max_length=80),
               images: list[UploadFile] = File(..., description="several frames of the same person")) -> dict:
        if not 1 <= len(images) <= max_enroll:
            raise HTTPException(400, f"send between 1 and {max_enroll} images")
        frames = [decode_image(f.file.read(), max_bytes) for f in images]
        with lock:
            res = pipe.enroll(name, frames)
        return res.to_dict()

    @app.get("/api/identities")
    def identities() -> list[dict]:
        rows = attendance.rows() if attendance is not None else []
        counts = Counter(r.get("ID") for r in rows)
        last = {}
        for r in rows:
            last[r.get("ID")] = r.get("timestamp")
        return [{**i, "check_ins": counts.get(i["id"], 0), "last_check_in": last.get(i["id"])}
                for i in pipe.list_identities()]

    @app.delete("/api/identities/{identity_id}")
    def remove_identity(identity_id: str) -> dict:
        with lock:
            if not pipe.remove_identity(identity_id):
                raise HTTPException(404, f"no identity with ID {identity_id}")
        return {"removed": identity_id}

    @app.get("/api/attendance")
    def attendance_log(date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
                       identity_id: Optional[str] = None, limit: int = Query(200, ge=1, le=5000)) -> dict:
        rows = attendance.rows(date=date, identity_id=identity_id, limit=limit) if attendance is not None else []
        return {"count": len(rows), "rows": list(reversed(rows))}

    return app


def main(argv=None) -> int:                                     # pragma: no cover
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser(description="Run the Backend-Core API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--config", help="alternative config.yaml")
    a = ap.parse_args(argv)
    uvicorn.run(create_app(config=a.config), host=a.host, port=a.port)
    return 0
