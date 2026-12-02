"""The only entry point used by the GUI: ``verify(image)`` and ``enroll(name, images)``.

Order of work for one frame (Suggested Architecture, Section 3):

1. ``detector``   find the subject's face and level the eyes; no face -> NO FACE
2. ``liveness``   a spoof stops the run -> SPOOF (a spoofed face is never recognised)
3. ``recognizer`` embedding compared with every enrolled identity -> VERIFIED or NOT FOUND
4. ``emotion``    expression of the same live face, for display only

Enrollment (Section 4): capture several frames, keep the live ones, average their
embeddings, reject the person if they already match an enrolled identity
(USER ALREADY EXISTS), otherwise append a new row -> REGISTERED.

Each component is created from ``config.yaml`` on first use, or injected (tests, GUI).
"""
from __future__ import annotations

import time
from typing import Iterable, Optional

import numpy as np

from .config import load_config, resolve_path, select_device
from .logger import get_logger
from .preprocessing import crop_face, to_rgb_uint8
from .registry import NEW_MEMBER, IdentityRegistry
from .schemas import EnrollResult, MatchResult, Status, VerifyResult


class Pipeline:
    def __init__(self, config: dict | str | None = None, detector=None, liveness=None, recognizer=None,
                 emotion=None, registry: IdentityRegistry | None = None):
        self.cfg = config if isinstance(config, dict) else load_config(config)
        log_cfg = self.cfg.get("logging", {})
        self.log = get_logger("backend_core.pipeline", log_cfg.get("level", "INFO"), resolve_path(log_cfg.get("file")))
        self.device = select_device(self.cfg.get("device", "auto"))
        self._detector, self._liveness, self._recognizer, self._emotion = detector, liveness, recognizer, emotion
        self.registry = registry or IdentityRegistry(resolve_path(self.cfg["paths"]["registry_dir"]))

    # ------------------------------------------------------------------ lazy components
    @property
    def detector(self):
        if self._detector is None:
            from .detector import FaceDetector
            self._detector = FaceDetector.from_config(self.cfg)
        return self._detector

    @property
    def liveness(self):
        if self._liveness is None and self.cfg.get("liveness", {}).get("enabled", True):
            from .liveness import LivenessDetector
            model_dir = self.cfg["liveness"].get("minifasnet_dir")
            if model_dir:
                from .webcam_liveness import WebcamLiveness
                self._liveness = WebcamLiveness(resolve_path(model_dir))
            else:
                self._liveness = LivenessDetector.from_config(self.cfg, self.device)
            self.log.info("liveness model loaded (threshold %.4f)", self._liveness.threshold)
        return self._liveness

    @property
    def recognizer(self):
        if self._recognizer is None:
            from .recognizer import FaceRecognizer
            self._recognizer = FaceRecognizer.from_config(self.cfg, self.device)
            self.log.info("recognition model loaded (%s, %s, threshold %.4f)", self._recognizer.meta.get("arch"),
                          self._recognizer.metric, self._recognizer.threshold)
        return self._recognizer

    @property
    def emotion(self):
        if self._emotion is None and self.cfg.get("emotion", {}).get("enabled", True):
            from .emotion import EmotionRecognizer
            self._emotion = EmotionRecognizer.from_config(self.cfg, self.device)
            self.log.info("emotion model loaded (%d classes)", len(self._emotion.labels))
        return self._emotion

    def warm_up(self) -> "Pipeline":
        """Load every model now (avoids a delay on the first webcam frame)."""
        _ = self.detector, self.liveness, self.recognizer, self.emotion
        return self

    # ------------------------------------------------------------------ helpers
    def _crop(self, face, section: str) -> np.ndarray:
        return crop_face(face.aligned_frame, face.box, self.cfg.get(section, {}).get("crop_margin", 0.0))

    def _check_liveness(self, rgb, face):
        model = self.liveness
        if model is None:
            return None
        if hasattr(model, "predict_frame"):
            return model.predict_frame(rgb, face.box)
        return model.predict(self._crop(face, "liveness"))

    def check_enrollment_frame(self, image, bgr: bool = False):
        rgb = to_rgb_uint8(image, bgr=bgr)
        face = self.detector.detect(rgb)
        if face is None:
            return None, "no_face"
        live = self._check_liveness(rgb, face)
        if live is not None and not live.is_live:
            reason = "framing" if face.box.near_frame_edge(rgb.shape[1], rgb.shape[0]) else "spoof"
            return face, reason
        return face, None

    def _match(self, embedding: np.ndarray, use_margin: bool = True) -> MatchResult:
        rec = self.recognizer
        if len(self.registry) == 0:
            return MatchResult(False, None, None, None, float("-inf"), rec.threshold, rec.metric)
        scores = rec.score(embedding, self.registry.embeddings)
        ident, score = self.registry.best_match(scores)
        ok = ident is not None and rec.is_same(score)
        # Ambiguity rule: when two enrolled people score almost the same, report NOT FOUND instead of
        # guessing. recognition.min_margin is the gap required between the best and second best score
        # (0 disables it). The duplicate check at enrollment does not use it, so it stays strict.
        margin = float(self.cfg.get("recognition", {}).get("min_margin", 0.0)) if use_margin else 0.0
        if ok and margin > 0 and scores.size > 1:
            second = float(np.partition(scores, -2)[-2])
            ok = (score - second) >= margin
        return MatchResult(ok, ident.id if ok else None, ident.name if ok else None,
                           ident.status if ok else None, score, rec.threshold, rec.metric)

    # ------------------------------------------------------------------ public API
    def verify(self, image, bgr: bool = False) -> VerifyResult:
        """Identify the person in one frame (RGB by default; ``bgr=True`` for OpenCV frames)."""
        t, timings = time.perf_counter(), {}

        def lap(name):
            nonlocal t
            now = time.perf_counter(); timings[name] = round((now - t) * 1000, 1); t = now

        rgb = to_rgb_uint8(image, bgr=bgr)
        face = self.detector.detect(rgb); lap("detect")
        if face is None:
            return VerifyResult(Status.NO_FACE, timings_ms=timings)

        live = None
        if self.liveness is not None:
            live = self._check_liveness(rgb, face); lap("liveness")
            if not live.is_live:
                self.log.info("SPOOF (P(real)=%.3f < %.3f)", live.real_score, live.threshold)
                return VerifyResult(Status.SPOOF, box=face.box, liveness=live, timings_ms=timings)

        emb = self.recognizer.embed([self._crop(face, "recognition")])[0]; lap("embed")
        match = self._match(emb); lap("match")
        emo = self.emotion.predict(self._crop(face, "emotion")) if self.emotion is not None else None; lap("emotion")
        status = Status.VERIFIED if match.matched else Status.NOT_FOUND
        self.log.info("%s %s score=%.4f", status.value, match.name or "", match.score)
        return VerifyResult(status, box=face.box, liveness=live, match=match, emotion=emo, timings_ms=timings)

    def enroll(self, name: str, images: Iterable, bgr: bool = False, status: str = NEW_MEMBER) -> EnrollResult:
        """Register a new person from several frames."""
        name = (name or "").strip()
        if not name:
            return EnrollResult(Status.ENROLL_FAILED, message="A name is required.")
        en = self.cfg.get("enrollment", {})
        crops, rejected = [], {"no_face": 0, "spoof": 0}
        images = list(images)
        for img in images:
            face, reason = self.check_enrollment_frame(img, bgr=bgr)
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            crops.append(self._crop(face, "recognition"))

        need = min(int(en.get("min_live_frames", 1)), len(images)) if images else 1
        if len(crops) < max(1, need):
            return EnrollResult(Status.ENROLL_FAILED, name=name, frames_used=len(crops), frames_rejected=rejected,
                                message=f"Only {len(crops)} usable live frame(s); at least {need} are needed.")

        emb = self.recognizer.embed(crops).mean(axis=0)
        if en.get("duplicate_check", True):
            match = self._match(emb, use_margin=False)
            # The duplicate check compares two enrollment averages, which are far more similar for the
            # same person than one frame is. enrollment.duplicate_threshold (default: the recognition
            # threshold) lets two different but similar looking people both enrol.
            dup_thr = en.get("duplicate_threshold")
            if match.matched and dup_thr is not None and match.score < float(dup_thr):
                match = MatchResult(False, None, None, None, match.score, float(dup_thr), match.metric)
            if match.matched:
                return EnrollResult(Status.USER_ALREADY_EXISTS, identity_id=match.identity_id, name=match.name,
                                    frames_used=len(crops), frames_rejected=rejected, existing_match=match,
                                    message=f"This face is already enrolled as {match.name} (ID {match.identity_id}).")
        same_name = self.registry.find_by_name(name)       # a different face with the same name is allowed (IDs differ)
        ident = self.registry.add(name, emb, status=status)
        self.log.info("REGISTERED %s as ID %s from %d frames", name, ident.id, len(crops))
        note = f" Note: ID {same_name.id} has the same name; use the ID to tell them apart." if same_name else ""
        return EnrollResult(Status.REGISTERED, identity_id=ident.id, name=ident.name, frames_used=len(crops),
                            frames_rejected=rejected, message=f"{ident.name} registered with ID {ident.id}.{note}")

    # ------------------------------------------------------------------ registry management (admin view)
    def list_identities(self) -> list[dict]:
        """Enrolled people (no embeddings, no photos): ID, name and member status."""
        return [{"id": i.id, "name": i.name, "status": i.status} for i in self.registry.identities]

    def remove_identity(self, identity_id: str) -> bool:
        """Delete a person and their embedding (for re-enrolment or a removal request)."""
        ok = self.registry.remove(str(identity_id))
        if ok:
            self.log.info("REMOVED identity %s", identity_id)
        return ok


# ---------------------------------------------------------------------- module level API
_default: Optional[Pipeline] = None


def get_pipeline(config: dict | str | None = None) -> Pipeline:
    global _default
    if _default is None or config is not None:
        _default = Pipeline(config)
    return _default


def verify(image, bgr: bool = False) -> VerifyResult:
    return get_pipeline().verify(image, bgr=bgr)


def enroll(name: str, images: Iterable, bgr: bool = False) -> EnrollResult:
    return get_pipeline().enroll(name, images, bgr=bgr)
