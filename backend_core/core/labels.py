"""Class label dictionaries (class id -> name) and their consistency checks.

Rule: the order of the classes is fixed by training, never by hand. The single source of
truth is the ``labels.json`` file exported next to each model:

* emotion   ``weights/emotion_detection/labels.json``  (written by 02_emotion_detection_data_training.ipynb;
  ids follow the alphabetical class folders: 0 angry ... 6 surprised)
* liveness  ``weights/anti_spoofing/labels.json``      (0 spoof, 1 real; also ``class_mapping`` in model_config.json)

Other files that repeat the labels (``registry_data/emotions.csv`` for display names and
icons, ``model_config.json``) are checked against it when a model is loaded. A mismatch
raises ``LabelError`` at start-up instead of silently showing a wrong emotion or letting a
spoof through.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


class LabelError(ValueError):
    """The label files disagree with each other or with the model."""


@dataclass(frozen=True)
class EmotionClass:
    class_id: int
    label: str          # dataset folder name, e.g. "happy"
    display: str        # GUI text, e.g. "Happy"
    description: str = ""
    icon: str = ""


# ----------------------------------------------------------------------------- emotion
def load_emotion_labels(labels_json: str | Path) -> tuple[list[str], dict[str, str]]:
    """Ordered labels and display names from the model's labels.json.

    Accepts ``{"labels": [...], "table": [{"class_id", "folder", "display"}]}`` or a plain list.
    The table, when present, must give class ids 0..n-1 in the same order as ``labels``.
    """
    data = json.loads(Path(labels_json).read_text(encoding="utf-8"))
    labels = list(data["labels"] if isinstance(data, dict) else data)
    if len(set(labels)) != len(labels):
        raise LabelError(f"{labels_json}: duplicate labels {labels}")
    display = {}
    for row in (data.get("table", []) if isinstance(data, dict) else []):
        cid, folder = int(row["class_id"]), row["folder"]
        if cid >= len(labels) or labels[cid] != folder:
            raise LabelError(f"{labels_json}: table says class {cid} is '{folder}', labels list says "
                             f"'{labels[cid] if cid < len(labels) else 'nothing'}'")
        display[folder] = row.get("display", folder.title())
    return labels, display


def load_emotion_table(emotions_csv: str | Path | None, labels: list[str],
                       display: dict[str, str] | None = None) -> list[EmotionClass]:
    """One EmotionClass per class id, merging labels.json with ``emotions.csv`` (descriptions, icons).

    ``emotions.csv`` is optional, but if it exists it must list exactly the same labels
    with ``ID`` equal to the class id the model was trained with.
    """
    display = display or {}
    rows = {}
    if emotions_csv and Path(emotions_csv).exists():
        with open(emotions_csv, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows[r["label"]] = r
        if set(rows) != set(labels):
            raise LabelError(f"{emotions_csv} lists {sorted(rows)}, the model was trained on {sorted(labels)}")
        wrong = {l: int(r["ID"]) for l, r in rows.items() if int(r["ID"]) != labels.index(l)}
        if wrong:
            raise LabelError(f"{emotions_csv}: wrong ID for {wrong}; the trained order is "
                             + ", ".join(f"{i} {l}" for i, l in enumerate(labels)))
    return [EmotionClass(i, l, rows.get(l, {}).get("display") or display.get(l, l.title()),
                         rows.get(l, {}).get("description", ""), rows.get(l, {}).get("icon", ""))
            for i, l in enumerate(labels)]


# ----------------------------------------------------------------------------- liveness
def check_liveness_labels(model_config: dict, labels_json: str | Path | None = None) -> int:
    """Return the index of the class 'real', after checking that every file agrees on it."""
    mapping = model_config.get("class_mapping", {"spoof": 0, "real": 1})
    real = int(model_config.get("real_class_index", mapping.get("real", 1)))
    if mapping.get("real") != real:
        raise LabelError(f"model_config.json: class_mapping {mapping} disagrees with real_class_index {real}")
    if labels_json and Path(labels_json).exists():
        labels = json.loads(Path(labels_json).read_text(encoding="utf-8"))
        labels = labels["labels"] if isinstance(labels, dict) else labels
        expected = [k for k, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
        if list(labels) != expected:
            raise LabelError(f"{labels_json} is {labels}, model_config.json class_mapping gives {expected}")
    if int(model_config.get("num_classes", len(mapping))) != len(mapping):
        raise LabelError(f"model_config.json: num_classes {model_config.get('num_classes')} but {len(mapping)} classes mapped")
    return real
