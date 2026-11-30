# HANDOVER: Facial Recognition with Emotion & Liveness (state on 30/11/2026)

This file lets a new Claude session (or a teammate) pick up the backend work without any earlier chat.
It records the project rules, where everything lives, what is finished and verified, and the exact next steps.

> **How to start a new Claude session:** attach or point Claude to this file and paste the prompt in section 12.

---

## 1. Project in one paragraph

COS30082 Applied Machine Learning (Swinburne), group project "Facial Recognition with Emotion & Liveness":
a real-time webcam attendance system. A face is detected, checked for liveness (anti-spoofing), recognised
by comparing its embedding with registered people (open-set verification), and its emotion is shown as an
icon plus label. Unknown faces can be registered. Fully pre-trained models without our own training are NOT
allowed (transfer learning with partial fine-tuning is allowed). Face recognition must compare **two
approaches** (softmax classification vs triplet loss metric learning) and **two metrics** (cosine vs
Euclidean) with ROC / AUC.

Deliverables: GitHub code, group report (max 12 pages), demo video (5 to 10 min, single take), individual
report (max 5 pages), peer evaluation. Interview in Week 12.

## 2. Working rules (agreed with Hieu, keep them)

- Edit files **directly in the local folder** `D:\University\Sep_2026\Facial_Recognition_with_Emotion_and_Liveliness`.
- **Do NOT commit or push to GitHub until Hieu says so** ("Khoan commit lên github").
  When allowed: branch `feature/backend-core` from `develop`, PR into `develop`, never push to `main`.
- Every claim needs evidence (a file, a number, a run) and cited sources for the report.
- Academic text for reports: English, Swinburne style, no "-" (hyphen or dash) used as punctuation.
- Notebooks and reports in English; chat can be Vietnamese or English.
- Process and analyse ALL data (never a subset). `Data Processed/` mirrors the raw folders exactly
  (same sub-folders and file names, images only). Everything else goes to `Model Outputs/`.
- Team accuracy target: at least 80 % (see section 7 for where this is not realistic).
- Never overwrite a teammate's Drive folder (`Data Processed/*`, `Models/*`) without telling the team.

## 3. Team

| Person | Main work |
|---|---|
| Hieu (Truong Ngoc Gia Hieu) | Face recognition brick, backend integration, repo, sheet |
| Pahan | Anti-spoofing model (owner of `best.pt` and its notebooks) |
| Duc Anh | Emotion model (owner of the emotion process and training notebooks) |
| Ny | UI/UX and GUI (tasks 30 and 34), with Khai and Hoang supporting |
| Khai, Hoang | EDA (emotion, anti-spoofing), report sections, GUI support |

## 4. Where things live

**Local repo:** `D:\University\Sep_2026\Facial_Recognition_with_Emotion_and_Liveliness`

**GitHub:** the team repository under the account `hieugia090806` (check `git remote -v` in the local folder); branches `main` and `develop`.

**Google Drive project folder** (id `1th3v-C-ZbIj5bBT8pYuad5SpiiY6kAHb`), see `FOLDER_GUIDE.md` there:

| Folder | Content |
|---|---|
| `Face Recognition/`, `Anti-Spoofing/`, `Emotion Detection/` | raw datasets (read only) |
| `Data Processed/<task>/` | processed images only, same tree as raw |
| `Model Outputs/<task>/` | everything a notebook produces (checkpoints, reports, caches, zips) |
| `Models/` (id `11D54im-I6zyKaXs1SxjtmgifiuV-Wkel`) | final deployable models only |
| `Models/Face Recognition/` (id `1NtmcgaE5eXkP3gqX2kcgXZU3mIQlxo0u`) | EMPTY until face training is exported |
| `Models/Anti-Spoofing/` (id `1TPNrW9S4WITZjkJT2skdzGNEJB5GTfgK`) | best.pt + JSON files |
| `Models/Emotion Detection/` | emotion_efficientnet_b0.pt (+ TorchScript copy) + JSON files |
| `Models/Face Detection/` | YuNet onnx |

**Task sheet:** https://docs.google.com/spreadsheets/d/1o-jx6bx-zoGTZjBNSvWGwomdlgus35oQcUk6aJDVdMI
(tab "Weekly Tasks", sheetId 589944739). Columns: A No, B Task, C Description, D Desired Outcome,
E Start, F End, G Responsible, H/I links, J Status, K Note. Week header rows sit between tasks.
Task 31 = row 44 (face), task 32 = row 45 (anti-spoofing), task 33 = row 46 (emotion).
Task 34 = "Sketch and draw UI/UX".

## 5. Repository structure (backend)

```
README.md, requirements.txt, pytest.ini (pythonpath ., testpaths backend_core/tests), .gitignore
HANDOVER.md                      <- this file
backend_core/
  configs/config.yaml            all settings (detector, liveness, recognition, emotion, enrollment,
                                 smoothing, attendance, logging)
  core/
    pipeline.py      Pipeline.verify(image) / enroll(name, images); module-level verify, enroll, get_pipeline
    schemas.py       Status enum (VERIFIED, NOT FOUND, SPOOF, NO FACE, REGISTERED, USER ALREADY EXISTS,
                     ENROLL FAILED) + result dataclasses
    detector.py      YuNet (cv2.FaceDetectorYN) on a copy downscaled to max_side 640, eye alignment;
                     Haar fallback only on OpenCV 4 (OpenCV 5 has no Haar files)
    liveness.py      LivenessDetector (ResNet-18), P(real) >= threshold
    recognizer.py    FaceRecognizer: face_embedder_best.pt + deploy_config.json, flip TTA, cosine or -euclidean
    emotion.py       EmotionRecognizer (EfficientNet-B0, 7 classes)
    labels.py        LabelError; label order checks (labels.json is the single source of class order)
    preprocessing.py crop_face, CLAHE, preprocess_recognition / _emotion / _liveness (resize_backend pil|tensor)
    registry.py      identities.csv + embeddings/<ID>.npy (no photos stored), atomic writes
    attendance.py    AttendanceLog with 30 min cooldown, restores state after restart
    realtime.py      FrameSmoother (window 7, min_agree 4) + RealtimeSession (logs attendance on stable VERIFIED)
    architectures.py iResNet / MobileFaceNet (copied verbatim from training notebook), emotion and liveness builders
  weights/
    weights_manifest.json        drive paths, file ids, bytes, sha256 of every model file
    face_detection/              face_detection_yunet_2023mar.onnx (committed, 232,589 bytes)
    anti_spoofing/               best.pt (local, not in Git) + model_config, threshold, labels, preprocessing_config, TRAINING_SUMMARY.md
    emotion_detection/           emotion_efficientnet_b0.pt (local, not in Git) + labels, model_config, preprocessing_config, TRAINING_SUMMARY.md
    face_recognition/            face_embedder_best.pt (local, not in Git) + deploy_config.json + TRAINING_SUMMARY.md
  registry_data/emotions.csv     ID,label,display,description,icon (0 angry ... 6 surprised); everything else here is personal data, ignored by Git
  scripts/
    download_weights.py   --only face_recognition|emotion_detection|anti_spoofing  [--optional] [--slim] [--drive-root PATH]
    demo_cli.py           verify --image X | verify --webcam 0 | enroll --name N (--images a b c | --webcam 0) | list | remove --id | attendance [--date]
    enroll_from_folder.py <folder> [--max-images 10] [--detect]
    evaluate_pipeline.py  <eval_root with known/ unknown/ spoof/> [--enroll-images 3] [--out eval_results]
    extract_dataset.py
  tests/                  55 tests, all passing with the real weights (8 real-model tests skip without them)
  api/                    FastAPI server for the web frontend (server.py, adapters.py), contract in backend_core/API.md
  training/
    face_recognition/     01a..01d EDA, 02_..._classication_data_process, 02_..._classication_data_training,
                          02_..._verification_data_process, 02_..._verification_data_training (file names keep the typo "recogition/classication")
    emotion_detection/    01 EDA, 02_emotion_detection_data_process (Duc Anh), 02_emotion_detection_data_training (Duc Anh),
                          emotion_pipeline.py, results/
    anti_spoofing/        01 EDA, 02_anti_spoofing_data_process + 02_anti_spoofing_data_training (Pahan, with outputs), results/
```

**Lego design:** three bricks (face, anti-spoofing, emotion), each with its own contract, finished and
tested alone, then joined in `core/pipeline.py`. Order inside `verify()`:
detect -> liveness (SPOOF stops here) -> recognition (VERIFIED / NOT FOUND) -> emotion (display only).
The web GUI calls the HTTP API (`backend_core/API.md`), which wraps `verify`, `enroll`, `RealtimeSession.process` and the admin functions.

## 6. Status of each brick (verified 26/11 to 30/11/2026)

**All three bricks are trained and verified with their real models (30/11). Backend code is COMPLETE (30/11, 21:00):
FastAPI layer for the web frontend added and tested; 55 tests pass with the real weights. Hieu ran pytest on his PC:
47 passed before the API was added. What is left is measurement, not code: end-to-end evaluation on real team photos
(phase 4), the webcam / GUI session (phase 5), and the frontend adapter that calls the API (Ny's team or Claude).**

### Backend API (added 30/11)
- `backend_core/api/` (`server.py`, `adapters.py`): `python -m backend_core.api` -> http://127.0.0.1:8000 (`/docs`).
  Endpoints: GET /api/health, /api/config, /api/emotions; POST /api/verify (one image), POST /api/stream/{session}/frame
  (webcam, smoothed with FrameSmoother, writes attendance with cooldown), DELETE /api/stream/{session}; POST /api/enroll
  (name + images); GET /api/identities (with check-in count and last check-in), DELETE /api/identities/{id};
  GET /api/attendance?date&identity_id&limit. Responses contain `analysis` = the frontend's `AnalysisResult`
  (`frontend_gui/web/src/analysis.ts`), plus `status`, `details`, `check_in`, `timings_ms`. Contract + TypeScript example:
  `backend_core/API.md`. CORS allows the Vite ports 5173/4173 (`api` section of config.yaml). One lock around inference.
- Core additions: `Pipeline.list_identities()`, `Pipeline.remove_identity(id)`, enrol message notes a duplicate NAME
  (different face, different ID is allowed), `AttendanceLog.rows(date, identity_id, limit)`; `demo_cli enroll --webcam 0`
  (captures 5 frames 0.6 s apart with pose hints), `demo_cli remove --id`, `demo_cli attendance --date`.
- `tests/test_api.py` (8 tests, stub detector/liveness): AnalysisResult shape and normalised bounds, NOT FOUND -> enrol ->
  VERIFIED, duplicate face -> USER ALREADY EXISTS, SPOOF withholds identity and emotion, NO FACE, stream CHECKING -> VERIFIED
  with exactly one attendance row, identities and attendance endpoints, remove + 404, bad image 400, CORS.
- Real-model smoke test of the running server (sandbox CPU): health shows all 4 models (iresnet34 cosine 0.1973, liveness
  0.7810); an empty frame -> NO FACE; a low-resolution dataset face pasted on a grey canvas -> SPOOF (P(real) 0.005), and
  enrolment with such frames -> ENROLL FAILED (spoof 2, no face 1): the liveness gate works. Real faces must be tested on
  a webcam (phase 5).
- requirements.txt: + fastapi, uvicorn, python-multipart, httpx.

### Brick 2: Anti-spoofing (task 32): backend DONE
- `best.pt` placed locally: 111,965,477 bytes, sha256 `4498bb41e34d8d8759d7c562556a8479a14530b2b623698e505859e839052de8`.
- Loads with `strict=True`; checkpoint key `model_state_dict`; fc = Linear(512, 2); epoch 13;
  class_mapping spoof 0 / real 1; threshold **0.7810383439064026** (minimum validation ACER).
- Test results: ACER 0.0859, AUC 0.9584, APCER 0.0413, BPCER 0.1306, EER 0.0797 (7,580 test images).
- Training used the original LCC-FASD crops; resize = torchvision `Resize` BEFORE `ToTensor` (confirmed by
  Pahan) = PIL bilinear, so `liveness.resize_backend: pil` in config.yaml. PIL vs tensor resize changes logits by 0.27 to 0.60.
- DONE 28/11 (Pahan): `02_anti_spoofing_data_process.ipynb` restored `Data Processed/Anti-Spoofing/` (18,827/18,827,
  PIL bilinear 256 x 256 PNG, staged then published, old folder backed up in `Model Outputs/Anti-Spoofing/task32_restore/`);
  manifest+config fingerprint `728daa...` equals the `data_id` stored in best.pt. `02_anti_spoofing_data_training.ipynb`
  RE-EVALUATES the saved checkpoint (it resumes after epoch 15, so no retraining; the per-epoch log of the original run
  is not in the notebook, only its history): all five test metrics and the confusion matrix [[6966, 300], [41, 273]]
  reproduced with difference 0.0. Outputs in `Model Outputs/Anti-Spoofing/task32_reproduction/<run>/`. Both notebooks
  are in the repo. Say "re-evaluated", not "retrained", in the report and interview.
- Still to do: webcam test; report limitations (9 people and 77 duplicate groups leak between train and dev,
  threshold varied 0.02 to 0.90 across epochs, overfitting, flip only augmentation).

### Brick 3: Emotion (task 33): backend DONE
- `emotion_efficientnet_b0.pt` placed locally: 16,365,519 bytes, sha256 `fd03dca2357ea10f3f1e4160c5a44ebeca3c62ce1c913930f3585e84543aba30`.
  Loads in EmotionRecognizer, 7 probabilities summing to 1, 39 tests pass.
- Preprocessing: grey -> 224 x 224 bicubic -> grey copied to 3 channels -> ImageNet normalisation, no CLAHE.
  Backend vs Duc Anh's pipeline: difference 0.0 in tensor and probabilities. Decision: option A (keep this model).
- Results: validation acc 0.7125 / macro F1 0.6990 (best epoch 17); test acc **0.7041** / macro F1 **0.6862** (7,145 images).
  Weakest classes: fearful (F1 0.565), sad (F1 0.569). Data: 25,134 train / 2,810 val / 7,145 test.
- The duplicate notebook `02_emotion_detection_model_data_process.ipynb` was deleted. A wrong file
  `emotion_best_resnet18.pth` (older ResNet-18 run, val acc 0.634) was removed; do not use it.
- Data restored (26/11, task 28 Completed): Duc Anh re-ran `02_emotion_detection_data_process.ipynb` with
  `REMOVE_STALE = True`. Coverage check passed: 35,899 raw = 35,089 processed + 810 excluded with reasons (13 blank,
  148 conflicting labels, 649 training images identical to test images); 417 stale files removed, 8,796 rewritten;
  section 7 confirms 25,134 / 2,810 / 7,145. That notebook WITH outputs is now the repo copy.
- Still to do: webcam test during integration; report discussion (section 7); first line of the process notebook
  says "Task __", set it to Task 28.

### Brick 1: Face recognition (task 31): DONE and verified with the real model (30/11)
- Verification notebook run by Minh Hoang on his RTX 3060 (30/11), no error. Pre-flight: 4 models, centroids and
  thresholds all present. 69,101 verification images embedded (coverage 100 %). Exported **iresnet34_triplet + cosine**,
  threshold **0.19727131724357605**, test AUC 0.9904, TAR @ FAR 1 % 0.9155, accuracy at val threshold 0.9621 (8,000
  test_data trials). Files received in `C:\Users\DELL\Downloads\verification_full_outputs\` (+ zip 630 MB).
- Backend check (Claude, 30/11): `face_embedder_best.pt` (102,167,417 bytes, sha256 `876aa024ec4690bc...a716dd0994`)
  loads with strict=True; backend preprocessing equals the notebook's `preprocess_face` (max difference 0.0 on 4 image
  sizes); re-scoring a processed test pair gives 0.6508 vs 0.6503 in the notebook (bf16 vs fp32); image vs mirror 0.9997;
  enrolment + duplicate detection work (same face again -> matched, score 1.0; noise -> not matched). New
  `tests/test_recognizer_real.py` (8 tests, skip without the weights): **47 tests pass**.
- Added to the repo: `weights/face_recognition/deploy_config.json` + `TRAINING_SUMMARY.md`, manifest bytes/sha256,
  `training/face_recognition/results/` (auc_summary.csv, roc_verification.png, score_distributions.png,
  verification_report.json, coverage files), the executed verification notebook, README result rows.
- DONE 30/11 (Hieu): face_embedder_best.pt copied into `backend_core\weights\face_recognition\`; both deploy files in
  Drive `Models/Face Recognition/` (ids 1RKcJJ1PDNGWu47ZnqBT91uIlfrdBZHuh and 1L9GlpXyniQ6Eoz9rt3y_y2oUHPUAWYuK, written in
  weights_manifest.json); verification outputs and the whole classification_data run (4 best + 4 last checkpoints,
  centroids, histories, curves, summaries, val/test reports) uploaded to `Model Outputs/Face Recognition/` and checked
  file by file against the local copies (sizes equal).
- Note: the coverage table of section 2.7 shows "notebook for this split not run yet" for train/val/test only because the
  process notebooks' coverage_audit.json files were not on Minh Hoang's disk; the data itself was complete (100 % of manifests).

#### Classification run (27 to 28/11)
- `02_face_recogition_classication_data_training.ipynb` FINISHED on 27 to 28/11 on Minh Hoang's PC (RTX 3060,
  Windows, project copy at `F:\Codex-notebook-runs\fun-x20`), NOT on Colab: 29/29 cells, no error, training 6 h 51 min
  (last session resumed from checkpoints). Data: 380,699 train images of 4,000 identities, 8,003 val, 8,000 test
  (100 % of the processing manifests). The run notebook with outputs is 39 MB (too big for the device bridge):
  Hieu copies it by hand into `backend_core/training/face_recognition/`.
- **IMPORTANT:** its outputs (`Model Outputs/Face Recognition/classification_data/...`) are on that PC's F: drive.
  Drive still holds only an old partial run (`iresnet34_softmax_best.pt` alone, no centroids, no thresholds.json),
  which is why the verification notebook stopped on 28/11 with "2 prerequisite(s) missing". Fix = copy the folder
  from the F: drive to Drive (or run the verification notebook on the same PC).
- Settings: batch 256, 512-d embedding, softmax 30 epochs (label smoothing 0.1, SGD Nesterov, warm up + cosine),
  triplet 10 epochs (margin 0.3, P 64 x K 4, initialised from our softmax model, early layers frozen), bf16 on the
  RTX 3060, `TIME_BUDGET_HOURS = 8` (added 27/11), up to 3 extra rounds of 5 epochs. The extra rounds restarted the
  learning rate and never beat the main run (best epochs: iresnet34 softmax 29, triplet 25; mobilefacenet softmax 44, triplet 24).
- **Results on test_data trial pairs (4,000 genuine + 4,000 impostor), threshold fitted on val_data:**

  | Model | Metric | AUC | Accuracy at val threshold | TAR @ FAR 1 % |
  |---|---|---|---|---|
  | iresnet34 triplet | cosine | **0.9904** | **0.9621** | **0.9155** |
  | iresnet34 triplet | euclidean | 0.9834 | 0.9349 | 0.7705 |
  | iresnet34 softmax | cosine | 0.9822 | 0.9442 | 0.8432 |
  | iresnet34 softmax | euclidean | 0.8816 | 0.8202 | 0.5648 |
  | mobilefacenet triplet | cosine | 0.9867 | 0.9470 | 0.8385 |
  | mobilefacenet triplet | euclidean | 0.9564 | 0.8931 | 0.6912 |
  | mobilefacenet softmax | cosine | 0.9666 | 0.9121 | 0.7442 |
  | mobilefacenet softmax | euclidean | 0.7935 | 0.7392 | 0.3928 |

  Closed-set top 1 on test: iresnet34 softmax 0.9180, mobilefacenet softmax 0.9000 (softmax layer).
  Val scoreboard: 31 of 40 numbers >= 80 %; the 9 below are "gallery/probe accuracy" (0.39 to 0.63), a much harder
  1-image-per-identity identification among 4,000 people, NOT the verification metric the brief asks for.
- Report points: triplet > softmax on both backbones; cosine > Euclidean, a large gap for softmax (embeddings are not
  length normalised, so the norm disturbs Euclidean distance) and a small gap for triplet (trained on L2 normalised
  embeddings); iresnet34 (27.5 M parameters) > mobilefacenet (3.3 M, about 20 times smaller, fallback if webcam FPS is too low).
- Expected deployed model: **iresnet34 triplet + cosine** (the verification notebook exports the highest AUC).
- Notebook changes 27/11 (classification): data loaded from ONE raw zip and rebuilt with `preprocess_face`, verified by
  MD5 against the manifest and a 2,000 file byte check against Data Processed (falls back to the file copy otherwise;
  `fast_load_check.json`); `N_IO_WORKERS` 16; `TIME_BUDGET_HOURS`.
- Notebook changes 28/11 (verification): stronger pre-flight check (4 models, centroids and val thresholds of EVERY
  model, file dates, clear fix message); new section **2.5b** scores `verification_pairs_val.txt` automatically if the
  file is placed anywhere under `Face Recognition/` (results `auc_summary_official_pairs.csv`, `roc_official_pairs.png`,
  also in verification_report.json). Tested end to end on a synthetic project (classification quick test -> verification
  -> export -> backend `FaceRecognizer` loads `face_embedder_best.pt`: same person 0.98, different person 0.26 cosine).
- **Risk:** `verification_pairs_val.txt` is NOT on our Drive. Without it the AUC comes from test_data pairs (never used
  for training or thresholds). Download it from the original Kaggle dataset if possible, else justify and ask the tutor.

## 7. Facts and sources for the report

- Emotion accuracy 70.41 % is below the 80 % target, but on FER2013 the best published single network reaches
  73.28 % (Khaireddin and Chen, 2021, arXiv:2105.03588) and an ensemble of deep CNNs 75.2 % (Pramerdorfer and
  Kampel, 2016, arXiv:1612.02903). Report macro F1 because of imbalance (disgusted: 110 test images).
- Liveness metrics follow ISO/IEC 30107-3 (APCER, BPCER, ACER); report AUC and EER too.
- Face verification threshold: Youden's J on validation pairs only; never refit on test.
- Learning rate scaling in the face notebook: linear scaling rule (Goyal et al., 2017).

## 8. Next steps (detailed plan, in order)

**Phase 1: classification (DONE 28/11, see section 6)**
1. Copy the WHOLE folder `F:\Codex-notebook-runs\fun-x20\Model Outputs\Face Recognition\classification_data\` from
   Minh Hoang's PC to Drive `Model Outputs/Face Recognition/classification_data/` (overwrite the old partial files).
   Must include: `train_data/models/*_best.pt` (4), `train_data/models/centroids_*.npy` (4), `train_data/label_map.json`,
   `norm_stats.json`, `manifest.csv`, `training_summary.json`, `val_data/thresholds.json` and the val/test reports.
   Alternative: run the verification notebook on that same PC (no upload needed first).
2. Copy the 39 MB run notebook into `backend_core/training/face_recognition/` (evidence for the report).

**Phase 2: verification notebook (DONE 30/11)**
3. Run `02_face_recogition_verification_data_training.ipynb` (28/11 version): Colab T4 or the RTX 3060 PC,
   `QUICK_TEST = False`. The pre-flight table must be all True and say "4 models".
4. Outputs in `Model Outputs/Face Recognition/verification_data/`: auc_summary.csv, roc_verification.png,
   score_distributions.png, pair_scores.csv, trial_pairs.csv, verification_report.json, verification embeddings,
   `deploy/face_embedder_best.pt`, `deploy/deploy_config.json`, TorchScript copy, face_recognition_best_model.zip.
5. Check deploy_config.json: `score_threshold` not null, `similarity` cosine, `arch` iresnet34, `img_size` 64.
6. Optional: put `verification_pairs_val.txt` under `Face Recognition/` before step 3 to get section 2.5b results.

**Phase 3: plug the face model into the backend (DONE 30/11 except the manual copies listed in section 6)**
8. Copy ONLY face_embedder_best.pt + deploy_config.json to `Models/Face Recognition/`; put them in
   `backend_core/weights/face_recognition/` (or `python backend_core/scripts/download_weights.py --only face_recognition`).
9. Claude: add file id, bytes, sha256 to weights_manifest.json; keep deploy_config.json in the repo; create
   `backend_core/training/face_recognition/results/` (auc_summary.csv, roc_verification.png, thresholds.json,
   training_summary.json, verification_report.json, curves); write weights/face_recognition/TRAINING_SUMMARY.md.
10. Claude: brick test with the real model: strict load, flip embeddings cosine > 0.99, backend preprocessing
    equals notebook preprocessing (difference 0.0), same-person pairs >= threshold and different-person pairs
    < threshold on a few test_data identities, add `test_recognizer_real.py` (skips when no .pt), all tests pass.
11. Registry: `python -m backend_core.scripts.enroll_from_folder <folder> --max-images 5`, then `demo_cli list`;
    enrolling the same face again must give USER ALREADY EXISTS.

**Phase 4: integration (code DONE 30/11: API + tests; measurement still to do)**
12. Build `eval_set/known/<person>/`, `eval_set/unknown/<person>/`, `eval_set/spoof/` (LCC-FASD spoof test images).
13. `python -m backend_core.scripts.evaluate_pipeline eval_set --enroll-images 3 --out eval_results`
    -> per_image.csv, summary.json (VERIFIED rate, NOT FOUND rate, SPOOF rate, timings). Targets: result within 2 s, at least 15 FPS.
14. Fix integration issues (crop margins, BGR vs RGB); write the reason for every config change in config.yaml.

**Phase 5: webcam (last, whole team)**
15. Each member: `python -m backend_core.scripts.demo_cli enroll --name "<Name>" --images a.jpg b.jpg c.jpg d.jpg e.jpg`.
16. `python -m backend_core.scripts.demo_cli verify --webcam 0`: enrolled live face -> VERIFIED + emotion + attendance
    log; stranger -> NOT FOUND; printed photo / phone screen -> SPOOF; happy, neutral, surprised recognised;
    cooldown (no second log within 30 min).
17. Save small webcam result tables in each `training/<task>/results/`.

**Phase 6: documentation**
18. Update README.md and backend_core/README.md (models, results, commands, test count).
19. Sheet: task 31 Completed with numbers; tasks 32 and 33 webcam results; add task 35 "Integrate the three bricks".
20. Report, face section: softmax vs triplet, cosine vs Euclidean, ROC / AUC, threshold choice, hyperparameters
    (hyperparameters.json), losses, the trial-pairs explanation.
21. DONE: `backend_core/API.md` (endpoints, response format, TypeScript adapter). Still to do: the frontend adapter in
    `frontend_gui/web` (send a webcam frame every ~300 ms to /api/stream/{session}/frame, Register wizard -> /api/enroll,
    History -> /api/attendance, People -> /api/identities).

**Phase 7: GitHub (only when Hieu allows)**
22. Branch `feature/backend-core` from `develop`, commits per brick, PR into develop. Before committing: no .pt,
    no images, no identities.csv in the diff; pytest passes.

**Backend is DONE when:** all three weights folders complete and each brick tested with its real model;
pytest passes; evaluate_pipeline summary exists; webcam table covers the 4 scenarios; README, sheet and report
evidence updated; merged into develop (when allowed).

**Waiting on teammates:** Duc Anh's emotion report section; the frontend adapter (Ny's team, unless Claude is asked);
each member's photos for the phase 4 evaluation (8 face photos each, plus unknown and spoof photos). Pahan's notebooks,
the data restores and all Drive uploads are DONE.

## 9. Known pitfalls (learned the hard way)

- A notebook run on someone's own PC writes its outputs to THAT PC; the next notebook on Colab will not see them.
  Always copy `Model Outputs/...` to Drive after a local run.
- An editor (VS Code / Jupyter) holding a notebook open can silently overwrite a file Claude just wrote (happened
  27/11 at 09:51). Close the notebook in the editor before Claude edits it, and check the file size afterwards.

- Google Drive connector cannot download files larger than about 10 MB; the device bridge commit limit is
  about 30 MB. Big weights must be copied by hand or with download_weights.py / gdown.
- Haar cascades are missing in OpenCV 5 -> YuNet is the default; YuNet misses large close-up faces, so it runs on a
  copy with the longer side at most 640 px.
- Class order comes ONLY from each model's labels.json; labels.py raises LabelError if emotions.csv, threshold.json
  or the classifier head disagree. Never hard-code class indices.
- torchvision Resize on a PIL image differs from Resize on a tensor (antialias); anti-spoofing needs `pil`.
- Notebooks that write to `Data Processed/` with OVERWRITE_EXISTING = True can destroy a teammate's data;
  check the last modifying user on Drive before running someone else's processing step.
- `Models/<task>/` must hold only the deployable files; all checkpoints stay in `Model Outputs/`.
- Colab: always choose T4 GPU before running training; on CPU the face notebook stalls while copying 380,699 images.

## 10. How to run locally

```bash
pip install -r requirements.txt
python -m pytest                                   # 55 tests
python backend_core/scripts/download_weights.py   # all required weights (or --only <module>)
python -m backend_core.scripts.demo_cli verify --image some_face.jpg
python -m backend_core.scripts.demo_cli enroll --name "Hieu" --webcam 0
python -m backend_core.scripts.demo_cli verify --webcam 0
python -m backend_core.api                          # API for the web GUI on http://127.0.0.1:8000 (/docs)
```

## 11. Config values worth knowing (backend_core/configs/config.yaml)

| Section | Key values |
|---|---|
| detector | backend auto, YuNet onnx, score_threshold 0.8, max_side 640, min_face_size 60, align_eyes true |
| liveness | resize_backend pil, crop_margin 0.25, threshold from threshold.json (0.7810) |
| recognition | flip_tta true, crop_margin 0.0, threshold and similarity from deploy_config.json (overrides null) |
| emotion | crop_margin 0.1, input_size 224, bicubic, apply_clahe false |
| enrollment | frames 5, min_live_frames 4, duplicate_check on |
| smoothing | window 7, min_agree 4 (status CHECKING until stable) |
| attendance | registry_data/attendance_log.csv, cooldown 30 min |

## 12. Starter prompt for a new Claude session

```
I am Hieu (Swinburne, COS30082). Please read HANDOVER.md in my local folder
D:\University\Sep_2026\Facial_Recognition_with_Emotion_and_Liveliness first; it is the full state of my
project. Follow its working rules (edit the local folder directly, do not commit to GitHub until I say so,
evidence and sources for every claim, English academic style without "-" in report text).
Current step: <write which phase / step of section 8 you are on, and attach any new result files>.
```
