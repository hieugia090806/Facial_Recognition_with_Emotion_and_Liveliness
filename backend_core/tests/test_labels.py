"""Label dictionaries: one trained order, every other file checked against it."""
import csv
import json
import sys

import pytest
import torch

from backend_core.core.architectures import build_emotion_model
from backend_core.core.config import REPO_ROOT
from backend_core.core.emotion import EmotionRecognizer
from backend_core.core.labels import LabelError, check_liveness_labels, load_emotion_labels, load_emotion_table
from backend_core.core.liveness import LivenessDetector

W = REPO_ROOT / "backend_core" / "weights"
EMO_LABELS = W / "emotion_detection" / "labels.json"
EMO_CSV = REPO_ROOT / "backend_core" / "registry_data" / "emotions.csv"
ANTI_CFG = W / "anti_spoofing" / "model_config.json"


def test_committed_emotion_files_follow_the_training_order():
    """labels.json, emotions.csv and the training code (emotion_pipeline.LABELS) give the same id -> emotion."""
    sys.path.insert(0, str(REPO_ROOT / "backend_core" / "training" / "emotion_detection"))
    import emotion_pipeline as ep
    labels, display = load_emotion_labels(EMO_LABELS)
    assert labels == ep.LABELS
    table = load_emotion_table(EMO_CSV, labels, display)
    assert [(c.class_id, c.label) for c in table] == list(enumerate(ep.LABELS))
    assert table[3].label == "happy" and table[3].display == "Happy" and table[3].icon
    assert all(c.icon and c.display for c in table)


def test_committed_liveness_files_agree():
    cfg = json.loads(ANTI_CFG.read_text())
    assert check_liveness_labels(cfg, W / "anti_spoofing" / "labels.json") == 1      # 0 spoof, 1 real


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["ID", "label", "display", "description", "icon"])
        w.writeheader(); w.writerows(rows)


def test_emotions_csv_with_a_wrong_id_is_rejected(tmp_path):
    rows = list(csv.DictReader(open(EMO_CSV, encoding="utf-8")))
    rows[0]["ID"], rows[3]["ID"] = "3", "0"                     # "0 is happy" by hand
    _write_csv(tmp_path / "e.csv", rows)
    labels, _ = load_emotion_labels(EMO_LABELS)
    with pytest.raises(LabelError, match="wrong ID"):
        load_emotion_table(tmp_path / "e.csv", labels)


def test_emotions_csv_with_a_missing_or_extra_label_is_rejected(tmp_path):
    rows = list(csv.DictReader(open(EMO_CSV, encoding="utf-8")))
    rows[1]["label"] = "contempt"
    _write_csv(tmp_path / "e.csv", rows)
    with pytest.raises(LabelError, match="trained on"):
        load_emotion_table(tmp_path / "e.csv", load_emotion_labels(EMO_LABELS)[0])


def test_labels_json_whose_table_disagrees_is_rejected(tmp_path):
    data = json.loads(EMO_LABELS.read_text())
    data["table"][0]["folder"] = "happy"
    (tmp_path / "labels.json").write_text(json.dumps(data))
    with pytest.raises(LabelError, match="class 0"):
        load_emotion_labels(tmp_path / "labels.json")


def test_emotion_model_with_a_different_number_of_classes_is_rejected(tmp_path):
    torch.save(build_emotion_model("efficientnet_b0", 6).state_dict(), tmp_path / "m.pt")
    with pytest.raises(LabelError, match="6 outputs"):
        EmotionRecognizer(tmp_path / "m.pt", W / "emotion_detection/model_config.json", EMO_LABELS)


def test_label_dictionary_for_the_gui(fake_weights):
    w = fake_weights / "emotion_detection"
    emo = EmotionRecognizer(w / "emotion_efficientnet_b0.pt", w / "model_config.json", w / "labels.json", EMO_CSV)
    d = emo.label_dictionary()
    assert list(d) == list(range(7)) and d[3]["label"] == "happy" and d[5]["display"] == "Sad"


def test_swapped_liveness_labels_are_rejected(fake_weights, tmp_path):
    a = fake_weights / "anti_spoofing"
    (tmp_path / "labels.json").write_text(json.dumps(["real", "spoof"]))
    with pytest.raises(LabelError, match="class_mapping"):
        LivenessDetector(a / "best.pt", a / "model_config.json", a / "threshold.json", labels=tmp_path / "labels.json")
    thr = json.loads((a / "threshold.json").read_text()); thr["positive_class_index"] = 0
    (tmp_path / "threshold.json").write_text(json.dumps(thr))
    with pytest.raises(LabelError, match="'real' is class 1"):
        LivenessDetector(a / "best.pt", a / "model_config.json", tmp_path / "threshold.json")
