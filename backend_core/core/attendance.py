"""Attendance log: one row per check-in, with a cooldown against duplicate entries.

File: ``registry_data/attendance_log.csv`` (personal data, ignored by Git). A person who
was checked in less than ``cooldown_minutes`` ago is not logged again, so standing in
front of the camera for a minute produces one row, not hundreds (Project Timeline, WBS 6.8:
"record attendance and prevent unintended duplicate entries").
"""
from __future__ import annotations

import csv
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

FIELDS = ["timestamp", "ID", "Name", "Status", "liveness_score", "emotion", "emotion_confidence", "match_score"]


@dataclass
class CheckIn:
    logged: bool                      # False when the person is inside the cooldown window
    timestamp: datetime
    identity_id: str
    name: str
    last_check_in: Optional[datetime] = None


class AttendanceLog:
    def __init__(self, path: str | Path, cooldown_minutes: float = 30.0, clock: Callable[[], datetime] | None = None):
        self.path = Path(path)
        self.cooldown = timedelta(minutes=float(cooldown_minutes))
        self.clock = clock or (lambda: datetime.now().astimezone())
        self._lock = threading.Lock()
        self._last: dict[str, datetime] = {}
        if self.path.exists():                      # restore the last check-in per person after a restart
            with open(self.path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    try:
                        t = datetime.fromisoformat(row["timestamp"])
                    except (KeyError, ValueError):
                        continue
                    if row.get("ID") and (row["ID"] not in self._last or t > self._last[row["ID"]]):
                        self._last[row["ID"]] = t

    @classmethod
    def from_config(cls, cfg: dict) -> "AttendanceLog":
        from .config import resolve_path
        a = cfg.get("attendance", {})
        return cls(resolve_path(a.get("file", "backend_core/registry_data/attendance_log.csv")), a.get("cooldown_minutes", 30))

    def last_check_in(self, identity_id: str) -> Optional[datetime]:
        return self._last.get(identity_id)

    def record(self, identity_id: str, name: str, member_status: str = "", liveness_score: float | None = None,
               emotion: str = "", emotion_confidence: float | None = None, match_score: float | None = None) -> CheckIn:
        """Append a check-in unless the same person checked in within the cooldown window."""
        with self._lock:
            now = self.clock()
            last = self._last.get(identity_id)
            if last is not None and now - last < self.cooldown:
                return CheckIn(False, now, identity_id, name, last)
            new_file = not self.path.exists()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                if new_file:
                    w.writeheader()
                w.writerow({"timestamp": now.isoformat(timespec="seconds"), "ID": identity_id, "Name": name,
                            "Status": member_status,
                            "liveness_score": "" if liveness_score is None else f"{liveness_score:.4f}",
                            "emotion": emotion,
                            "emotion_confidence": "" if emotion_confidence is None else f"{emotion_confidence:.4f}",
                            "match_score": "" if match_score is None else f"{match_score:.4f}"})
            self._last[identity_id] = now
            return CheckIn(True, now, identity_id, name, last)

    def rows(self, date: str | None = None, identity_id: str | None = None, limit: int | None = None) -> list[dict]:
        """Check-ins, oldest first. ``date`` is YYYY-MM-DD (local date of the timestamp); ``limit`` keeps the newest."""
        if not self.path.exists():
            return []
        with open(self.path, newline="", encoding="utf-8") as fh:
            out = list(csv.DictReader(fh))
        if date:
            out = [r for r in out if r.get("timestamp", "").startswith(date)]
        if identity_id:
            out = [r for r in out if r.get("ID") == identity_id]
        return out[-limit:] if limit else out
