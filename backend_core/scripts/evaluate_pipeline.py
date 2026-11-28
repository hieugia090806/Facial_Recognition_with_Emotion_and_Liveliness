"""End-to-end evaluation of the whole backend on labelled photos or webcam captures.

Expected folder layout (images of real people stay on Drive, never in Git)::

    eval_root/
      known/<person name>/*.jpg     the first --enroll-images of each person are enrolled,
                                     the rest must come back VERIFIED with that name
      unknown/*.jpg                  people who are not enrolled: must be NOT FOUND
      spoof/*.jpg                    photos of a printed photo or a phone screen: must be SPOOF

The registry used here is a temporary copy, so the real registry_data is never touched.
Outputs (in --out): ``per_image.csv``, ``summary.json`` and a printed table with the
accuracy per case, the confusion of expected vs returned status, and the time per frame
(mean and 95th percentile per stage), compared with the technical specification targets
(result within 2 s, at least 15 FPS).

Usage::

    python -m backend_core.scripts.evaluate_pipeline /content/drive/MyDrive/<project>/Evaluation --out eval_results
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
TARGET_LATENCY_S, TARGET_FPS = 2.0, 15.0          # Technical Specification, non-functional requirements


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS) if folder.exists() else []


def _load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def evaluate(pipe, root: str | Path, enroll_images: int = 3) -> tuple[pd.DataFrame, dict]:
    """Run the pipeline on every evaluation image. ``pipe`` must use a throw-away registry."""
    root = Path(root)
    rows, enrolled = [], {}
    for person in sorted(p for p in (root / "known").iterdir() if p.is_dir()) if (root / "known").exists() else []:
        files = _images(person)
        if len(files) <= enroll_images:
            continue
        res = pipe.enroll(person.name, [_load(f) for f in files[:enroll_images]])
        enrolled[person.name] = res.status.value
        for f in files[enroll_images:]:
            rows.append(("known", person.name, f))
    rows += [("unknown", "", f) for f in _images(root / "unknown")]
    rows += [("spoof", "", f) for f in _images(root / "spoof")]
    if not rows:
        raise SystemExit(f"no evaluation images found under {root}")

    expected = {"known": "VERIFIED", "unknown": "NOT FOUND", "spoof": "SPOOF"}
    records = []
    for case, person, f in rows:
        t0 = time.perf_counter()
        r = pipe.verify(_load(f))
        total_ms = (time.perf_counter() - t0) * 1000
        ok = r.status.value == expected[case] and (case != "known" or r.name == person)
        records.append({"case": case, "file": str(f.relative_to(root)), "expected_status": expected[case],
                        "expected_name": person, "status": r.status.value, "name": r.name or "",
                        "correct": ok, "match_score": r.match.score if r.match else None,
                        "liveness_score": r.liveness.real_score if r.liveness else None,
                        "emotion": r.emotion.label if r.emotion else "", "total_ms": round(total_ms, 1),
                        **{f"{k}_ms": v for k, v in r.timings_ms.items()}})
    df = pd.DataFrame(records)

    lat = df.total_ms / 1000
    summary = {
        "images": int(len(df)), "enrolled": enrolled,
        "accuracy_overall": float(df.correct.mean()),
        "accuracy_per_case": {c: float(g.correct.mean()) for c, g in df.groupby("case")},
        "images_per_case": {c: int(len(g)) for c, g in df.groupby("case")},
        "confusion": pd.crosstab(df.expected_status, df.status).to_dict(),
        "latency_s_mean": float(lat.mean()), "latency_s_p95": float(lat.quantile(0.95)),
        "fps_estimate": float(1 / lat.mean()) if lat.mean() > 0 else None,
        "stage_ms_mean": {c[:-3]: float(df[c].mean()) for c in df.columns if c.endswith("_ms") and c != "total_ms"},
        "targets": {"latency_s": TARGET_LATENCY_S, "fps": TARGET_FPS},
    }
    summary["meets_latency_target"] = summary["latency_s_p95"] <= TARGET_LATENCY_S
    summary["meets_fps_target"] = bool(summary["fps_estimate"] and summary["fps_estimate"] >= TARGET_FPS)
    return df, summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_root"); ap.add_argument("--out", default="eval_results"); ap.add_argument("--config")
    ap.add_argument("--enroll-images", type=int, default=3)
    a = ap.parse_args(argv)

    from backend_core.core import Pipeline
    from backend_core.core.config import load_config
    tmp = tempfile.mkdtemp(prefix="eval_registry_")
    pipe = Pipeline(load_config(a.config, overrides={"paths": {"registry_dir": tmp}})).warm_up()
    df, summary = evaluate(pipe, a.eval_root, a.enroll_images)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(pd.crosstab(df.expected_status, df.status, margins=True))
    print(json.dumps({k: summary[k] for k in ("accuracy_overall", "accuracy_per_case", "latency_s_mean",
                                              "latency_s_p95", "fps_estimate", "meets_latency_target",
                                              "meets_fps_target")}, indent=2))
    print(f"saved {out / 'per_image.csv'} and {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
