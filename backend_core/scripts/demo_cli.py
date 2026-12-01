"""Command line demo of the backend (no GUI needed).

Examples (from the repository root)::

    python -m backend_core.scripts.demo_cli verify --image path/to/photo.jpg
    python -m backend_core.scripts.demo_cli verify --webcam 0            # press q to quit
    python -m backend_core.scripts.demo_cli enroll --name "Nguyen Van A" --images a1.jpg a2.jpg a3.jpg a4.jpg a5.jpg
    python -m backend_core.scripts.demo_cli list
    python -m backend_core.scripts.demo_cli attendance
"""
from __future__ import annotations

import argparse
import json
import sys

import cv2

from backend_core.core import Pipeline, Status


def _read(path: str):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"cannot read image: {path}")
    return img


def _label(res) -> str:
    parts = [res.status.value]
    if res.name:
        parts.append(res.name)
    if res.liveness:
        parts.append(f"live {res.liveness.real_score:.2f}")
    if res.emotion:
        parts.append(res.emotion.display)
    return " | ".join(parts)


def run_webcam(pipe: Pipeline, index: int) -> None:
    """Live demo with frame smoothing and attendance logging (core/realtime.py)."""
    from backend_core.core.realtime import CHECKING, RealtimeSession
    session = RealtimeSession(pipe)
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"cannot open webcam {index}")
    colours = {"VERIFIED": (0, 200, 0), "SPOOF": (0, 0, 255), "NOT FOUND": (0, 200, 255), CHECKING: (200, 200, 200)}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = session.process(frame, bgr=True)
        if res.box:
            x, y, w, h = res.box.as_tuple()
            colour = colours.get(res.status, (255, 255, 255))
            parts = [res.status] + [p for p in (res.name,
                                                f"live {res.liveness_mean:.2f}" if res.liveness_mean is not None else None,
                                                res.emotion_display) if p]
            if res.check_in is not None and res.check_in.logged:
                parts.append("checked in")
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(frame, " | ".join(parts), (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        cv2.imshow("Backend-Core demo (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="alternative config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify"); g = v.add_mutually_exclusive_group(required=True)
    g.add_argument("--image"); g.add_argument("--webcam", type=int)
    e = sub.add_parser("enroll"); e.add_argument("--name", required=True); e.add_argument("--images", nargs="+", required=True)
    sub.add_parser("list")
    sub.add_parser("attendance", help="print the attendance log")
    a = ap.parse_args(argv)

    pipe = Pipeline(a.config)
    if a.cmd == "verify" and a.webcam is not None:
        run_webcam(pipe.warm_up(), a.webcam)
    elif a.cmd == "verify":
        print(json.dumps(pipe.verify(_read(a.image), bgr=True).to_dict(), indent=2, default=str))
    elif a.cmd == "enroll":
        print(json.dumps(pipe.enroll(a.name, [_read(p) for p in a.images], bgr=True).to_dict(), indent=2, default=str))
    elif a.cmd == "attendance":
        from backend_core.core.attendance import AttendanceLog
        rows = AttendanceLog.from_config(pipe.cfg).rows()
        for r in rows:
            print(f"{r['timestamp']}  {r['ID']}  {r['Name']:30s} {r['emotion']}")
        print(f"{len(rows)} check-ins")
    else:
        for i in pipe.registry.identities:
            print(f"{i.id}  {i.name:30s} {i.status}")
        print(f"{len(pipe.registry)} enrolled identities")
    return 0


if __name__ == "__main__":
    sys.exit(main())
