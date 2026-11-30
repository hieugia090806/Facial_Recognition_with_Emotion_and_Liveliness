# Backend-Core

All model and business logic of the system. No interface code lives here: the interface in `frontend_gui` calls the HTTP API in `api/` (see [API.md](API.md)), which wraps the public API of `core/pipeline.py`.

## What this part does

For every input frame the backend:

1. detects the face and levels the eyes (`core/detector.py`),
2. checks that the face is live (`core/liveness.py`); a spoof stops the run,
3. turns the face into an embedding and compares it with every enrolled identity (`core/recognizer.py`, `core/registry.py`),
4. reads the emotion of the same live face, for display only (`core/emotion.py`),
5. enrolls an unknown person on request, and rejects a person who is already enrolled,
6. on a webcam stream, reports a decision only when several frames agree and writes one attendance row per check-in (`core/realtime.py`, `core/attendance.py`),
7. serves all of this to the web frontend over HTTP (`api/server.py`, FastAPI), including the admin functions (list and remove people, attendance history).

Results: `VERIFIED` (ID, name, status, score), `NOT FOUND`, `SPOOF`, `NO FACE`, and during enrollment `REGISTERED` or `USER ALREADY EXISTS`.

## Folder structure

| Folder | Content |
|---|---|
| `configs/config.yaml` | Every tunable value: paths, thresholds, crop margins, enrollment frames. Thresholds default to the values fitted on validation data and saved next to each model. |
| `api/` | FastAPI server for the web frontend (`python -m backend_core.api`): verify, webcam stream with smoothing and attendance, enrolment, identities, attendance history, emotions, health. Returns the frontend's `AnalysisResult` type. Contract and TypeScript example in [API.md](API.md). |
| `core/` | Inference package. `pipeline.py` (the only entry point), `detector.py`, `liveness.py`, `recognizer.py`, `emotion.py`, `registry.py`, `realtime.py` (frame smoothing), `attendance.py` (check-in log with cooldown), `labels.py` (class id dictionaries and their consistency checks), `preprocessing.py` (one function per model, identical to training), `architectures.py` (network definitions copied from the training notebooks), `schemas.py`, `config.py`, `logger.py`. |
| `training/` | One folder per task with the notebooks in run order: `01_*_eda`, `02_*_data_process`, `02_*_training`. `results/` holds the metrics and figures of each trained model, copied from `Model Outputs` on Drive. |
| `weights/` | One folder per model with its `model_config.json`, labels and threshold (committed) and the weight file (downloaded, not committed). `weights_manifest.json` lists every weight file with its Drive location and size. |
| `registry_data/` | `emotions.csv` (fixed emotion table). At runtime also `identities.csv`, `embeddings/` and `attendance_log.csv`, which are personal data and are ignored by Git. No photos are stored. |
| `scripts/` | `download_weights.py`, `extract_dataset.py`, `demo_cli.py`, `enroll_from_folder.py`, `evaluate_pipeline.py` (end-to-end accuracy for known, unknown and spoof faces, and time per frame). |
| `tests/` | `pytest` suite. It builds small random models in the exact checkpoint formats, so it runs without the real weights. |

## Quick start

```bash
pip install -r requirements.txt
python -m backend_core.scripts.download_weights          # in Colab, after drive.mount
python -m pytest                                          # 55 tests (8 need the real face model, skipped without it)
python -m backend_core.scripts.demo_cli verify --webcam 0
python -m backend_core.api                                # API for the web frontend, docs at http://127.0.0.1:8000/docs
```

From Python or the GUI:

```python
from backend_core.core import verify, enroll
result = verify(frame_rgb)                # result.status, result.name, result.liveness, result.emotion
enroll("Nguyen Van A", five_frames_rgb)   # REGISTERED or USER ALREADY EXISTS

# webcam loop: smoothed decision + attendance log
from backend_core.core import Pipeline, RealtimeSession
session = RealtimeSession(Pipeline())
res = session.process(frame_bgr, bgr=True)  # res.status (CHECKING until frames agree), res.name, res.emotion_icon, res.check_in
```

## Models

| Task | Model | Trained by the team on | Selected by | Test result | Evidence |
|---|---|---|---|---|---|
| Face detection | YuNet (pre-trained OpenCV detector) | not trained | | | `weights/face_detection/` |
| Liveness | ResNet-18, layer4 and fc fine tuned | LCC-FASD, 8,299 training images | lowest validation ACER, threshold 0.7810 | ACER 0.0859, AUC 0.9584, APCER 0.0413, BPCER 0.1306 | `training/anti_spoofing/results/evaluation_results.json` |
| Emotion | EfficientNet-B0, fully fine tuned | 25,134 training images, 7 classes | best validation macro F1 (epoch 17) | accuracy 0.7041, macro F1 0.6862 | `training/emotion_detection/results/metrics.json`, `02_emotion_detection_data_training.ipynb` |
| Face recognition | iResNet-34 embedding trained with triplet loss (best of 2 backbones x softmax/triplet x cosine/Euclidean) | Kaggle classification data, 4,000 identities, 380,470 training images | highest verification AUC; threshold 0.1973 by Youden's J on val_data pairs | AUC 0.9904, TAR @ FAR 1 % 0.9155, accuracy 0.9621 | `training/face_recognition/results/`, `weights/face_recognition/TRAINING_SUMMARY.md` |

The emotion model was trained by `training/emotion_detection/02_emotion_detection_data_training.ipynb` on the images written by `02_emotion_detection_data_process.ipynb` (both by Pham Dinh Duc Anh), with the preprocessing in `training/emotion_detection/emotion_pipeline.py`: grey, 224 x 224 bicubic, three equal channels, ImageNet normalisation, and 810 documented exclusions (blank images, conflicting labels, training copies of test images). `core/preprocessing.py` reproduces it exactly (tested: identical tensors and identical probabilities).

## Label dictionaries (class id -> name)

The class order is fixed by training and is read only from the `labels.json` exported with each model. Other files that repeat the labels are checked against it when the model loads, and a mismatch stops the backend with `LabelError`.

| Model | Source of truth | Order | Checked against |
|---|---|---|---|
| Emotion | `weights/emotion_detection/labels.json` | 0 angry, 1 disgusted, 2 fearful, 3 happy, 4 neutral, 5 sad, 6 surprised | `registry_data/emotions.csv` (display name, description, icon), number of model outputs, `emotion_pipeline.LABELS` (test) |
| Liveness | `weights/anti_spoofing/labels.json` | 0 spoof, 1 real | `class_mapping` and `real_class_index` in `model_config.json`, `positive_class_index` in `threshold.json` |
| Face recognition | `registry_data/identities.csv` at runtime (`label_map.json` is used only during training) | enrolment order | not applicable |

To change a display name or an icon, edit `emotions.csv`. Never change the order or an ID by hand: that requires retraining.

## Working rules

- Work on the `develop` branch and open pull requests; never push directly to `main`.
- Clear notebook outputs before committing, except EDA notebooks whose outputs are evidence for the report.
- Never commit datasets, zip files, photos of real people, embeddings or weight files; weights are fetched with `scripts/download_weights.py`.
- Change thresholds only in `configs/config.yaml`, and tell the team.
- After retraining a model, copy its new JSON files into `weights/<task>/` and update `weights_manifest.json` (size and Drive file id).
