# Facial Recognition with Emotion and Liveliness

A computer vision pipeline that identifies a person from a face image or video stream, recognises their facial emotion, and verifies that the face belongs to a live person rather than a spoofing attempt (printed photo, screen replay or mask).

> **Unit:** Applied Machine Learning (COS30082), Swinburne University of Technology
> **Author:** Truong Ngoc Gia Hieu, Le Xuan Ny, Pham Nguyen Minh Hoang, Nguyen Quang Khai, Pahan Parithna, Pham Dinh Duc Anh

---

## Run Face Recognition Lab on Windows

Use PowerShell in the repository folder (the folder containing this README). Install Git, 64-bit Python 3.13 with the Windows Python launcher, and Node.js 22.12 or newer. The first run downloads the recognition, emotion, and webcam liveness models.

### 1. One-time setup

```powershell
git switch website_completed
git pull --ff-only
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt opencv-python==4.12.0.88
.\.venv\Scripts\python.exe -m backend_core.scripts.download_weights --only face_recognition
.\.venv\Scripts\python.exe -m backend_core.scripts.download_weights --only emotion_detection
npm.cmd --prefix frontend_gui/web ci
```

Fetch the tested MiniFASNet revision and generate the local webcam configuration. Run each block from the same repository folder. If a download fails, retry that command before continuing.

```powershell
git init .venv/Silent-Face-Anti-Spoofing
git -C .venv/Silent-Face-Anti-Spoofing fetch --depth 1 https://github.com/minivision-ai/Silent-Face-Anti-Spoofing.git b6d5f04ad78778917853b25c778acef6d5626d15
git -C .venv/Silent-Face-Anti-Spoofing checkout --detach FETCH_HEAD
.\.venv\Scripts\python.exe -c "from pathlib import Path; import yaml; c=yaml.safe_load(Path('backend_core/configs/config.yaml').read_text(encoding='utf-8')); c['liveness']['minifasnet_dir']='.venv/Silent-Face-Anti-Spoofing'; Path('.venv/webcam.yaml').write_text(yaml.safe_dump(c), encoding='utf-8')"
```

### 2. Start the app

In **PowerShell window 1**, start the backend and wait for `Application startup complete`.

```powershell
.\.venv\Scripts\python.exe -m backend_core.api --config .venv/webcam.yaml
```

In **PowerShell window 2**, open the same repository folder and start the GUI.

```powershell
npm.cmd --prefix frontend_gui/web run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open [Face Recognition Lab](http://127.0.0.1:5173/#demo). Choose **Enroll & People**, enter a name, start the camera, and capture five frames. Choose **Register person**, then open **Webcam** to try recognition. The [backend health check](http://127.0.0.1:8000/api/health) shows whether all four models loaded.

Keep both terminals open during use. Press **Ctrl+C** in each to stop. On later runs, repeat only step 2.


## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [System Architecture](#system-architecture)
4. [Project Structure](#project-structure)
5. [Getting Started](#getting-started)
6. [Dataset](#dataset)
7. [Usage](#usage)
8. [Models and Methodology](#models-and-methodology)
9. [Results](#results)
10. [Limitations and Ethical Considerations](#limitations-and-ethical-considerations)
11. [Future Work](#future-work)
12. [Use of Generative AI](#use-of-generative-ai)
13. [References](#references)
14. [License](#license)
15. [Contact](#contact)

---

## Overview

Face recognition systems are widely used for authentication and access control, but a recogniser alone can be fooled by a photo or video of the target person. This project combines three tasks in one pipeline:

| Task | Question answered | Output |
|------|-------------------|--------|
| **Face recognition** | Who is this person? | Identity label and similarity score |
| **Emotion recognition** | How does this person appear to feel? | One of the emotion classes (e.g. happy, sad, angry, neutral) |
| **Liveness detection** | Is this a real, live face? | `live` or `spoof` with a confidence score |

The identity result is accepted only when the liveness check passes, which makes the system more robust against presentation attacks.

## Features

- Face detection and alignment from images, video files and webcam streams
- Identity recognition using face embeddings and similarity matching
- Facial emotion classification
- Liveness (anti-spoofing) detection
- Evaluation scripts with standard metrics (accuracy, precision, recall, F1, confusion matrix, ROC/EER)
- Reproducible training and inference through configuration files

## System Architecture

```
Input (image / video / webcam)
        |
        v
 Face Detection and Alignment
        |
        +--------------------+--------------------+
        |                    |                    |
        v                    v                    v
 Liveness Detection   Face Recognition   Emotion Recognition
  (live / spoof)     (embedding + match)   (emotion class)
        |                    |                    |
        +--------------------+--------------------+
                             |
                             v
          Decision Logic: accept identity only if live
                             |
                             v
             Output: identity, emotion, liveness
```

## Project Structure

```
Facial_Recognition_with_Emotion_and_Liveliness/
├── README.md
├── requirements.txt
├── pytest.ini
├── documents/                     # brief, EDA reports, architecture documents (PDF)
├── backend_core/                  # MODELS + LOGIC ONLY
│   ├── configs/config.yaml        # every threshold, path and setting
│   ├── core/                      # inference package; pipeline.py is the only entry point
│   │   ├── pipeline.py            # verify(image), enroll(name, images)
│   │   ├── detector.py            # YuNet face detection + eye alignment
│   │   ├── liveness.py            # ResNet-18 anti-spoofing gate
│   │   ├── recognizer.py          # face embedding + cosine / Euclidean matching
│   │   ├── emotion.py             # EfficientNet-B0, 7 emotions
│   │   ├── registry.py            # identities.csv + embeddings (no photos)
│   │   ├── preprocessing.py       # one function per model, identical to training
│   │   ├── architectures.py       # network definitions from the training notebooks
│   │   └── schemas.py, config.py, logger.py
│   ├── training/                  # notebooks in run order, one folder per task
│   │   ├── face_recognition/      # 01a-01d EDA, 02 process, 02 training (softmax vs triplet)
│   │   ├── emotion_detection/     # 01 EDA, 02 process, emotion_pipeline.py, results/
│   │   └── anti_spoofing/         # 01 EDA, 02 process, results/
│   ├── weights/                   # model configs, labels, thresholds (+ downloaded weights)
│   ├── registry_data/             # emotions.csv; enrolled users at runtime (not in Git)
│   ├── scripts/                   # download_weights, extract_dataset, demo_cli, enroll_from_folder
│   └── tests/                     # pytest suite (runs without the real weights)
└── frontend_gui/                  # SCREEN + CAMERA ONLY
    ├── ui/
    ├── camera/
    └── assets/
```

Datasets and models stay on Google Drive, in the shared folder `Facial_Recognition_with_Emotion_and_Liveliness/` (see `FOLDER_GUIDE.md` there):

| Drive folder | Content |
|---|---|
| `Face Recognition/`, `Emotion Detection/`, `Anti-Spoofing/` | original datasets (read only) |
| `Data Processed/` | processed images only, same tree and file names as the raw data |
| `Model Outputs/` | everything the notebooks produce: EDA tables, manifests, checkpoints, curves, evaluation results |
| `Models/` | final deployable models only, one sub-folder per task (weights + config, labels, threshold) |

Weight files are copied from `Models/` into `backend_core/weights/` with `python -m backend_core.scripts.download_weights`.

## Getting Started

### Prerequisites

- Python 3.10 or later
- A webcam (optional, for the real-time demo)
- A CUDA-capable GPU (optional, recommended for training)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/hieugia090806/Facial_Recognition_with_Emotion_and_Liveliness.git
cd Facial_Recognition_with_Emotion_and_Liveliness

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Dataset

The dataset is approximately **1.1 GB**, which exceeds the free limits of Git LFS, so it is hosted on Google Drive and is **not** stored in this repository.

1. Download the dataset: **[Google Drive link](PASTE_YOUR_DRIVE_LINK_HERE)**
2. Extract it into the `data/` folder, or download it from the command line:

```bash
pip install gdown
gdown --fuzzy "PASTE_YOUR_DRIVE_LINK_HERE" -O data/dataset.zip
unzip data/dataset.zip -d data/
```

Expected layout after extraction:

```
data/
├── recognition/   # Face images grouped by identity
├── emotion/       # Face images grouped by emotion label
└── liveness/      # Live and spoof samples
```

| Subset | Purpose | Classes |
|--------|---------|---------|
| Recognition | Identity training and matching | Identities |
| Emotion | Emotion classification | Emotion labels |
| Liveness | Anti-spoofing | `live`, `spoof` |

> Dataset sources, licences and sample counts should be listed here once finalised. Faces are personal data: do not publish the dataset publicly unless you have the right to do so.

## Usage

### Get the trained weights

```bash
# In Colab after drive.mount('/content/drive'), or with Google Drive for desktop
python -m backend_core.scripts.download_weights
```

### Train

Run the notebooks in `backend_core/training/<task>/` in numeric order on a Colab GPU runtime: EDA (`01_*`), data processing (`02_*_data_process`), then training (`02_*_training`).

### Test

```bash
python -m pytest
```

### Run the demo

```bash
python -m backend_core.scripts.demo_cli verify --webcam 0
python -m backend_core.scripts.demo_cli verify --image path/to/photo.jpg
python -m backend_core.scripts.demo_cli enroll --name "Nguyen Van A" --images a1.jpg a2.jpg a3.jpg a4.jpg a5.jpg
```

The webcam demo draws a box on the face with the result, the liveness score and the emotion.

## Models and Methodology

| Component | Approach | Notes |
|-----------|----------|-------|
| Face detection | YuNet, pre-trained OpenCV detector (Haar cascade fallback on OpenCV 4) | Five landmarks; the eyes are used to level the face |
| Liveness detection | ResNet-18 (He et al. 2016) with transfer learning, layer4 and fc fine tuned | Class weighted cross entropy; threshold chosen by the lowest validation ACER |
| Face recognition | 512 dimensional embedding from iResNet (Deng et al. 2019) or MobileFaceNet (Chen et al. 2018); softmax classification and triplet loss (Schroff et al. 2015) compared | Cosine similarity and Euclidean distance compared by ROC AUC; threshold from Youden's J on validation pairs |
| Emotion recognition | EfficientNet-B0 (Tan and Le 2019), fully fine tuned | Label smoothing 0.1; best epoch by validation macro F1 |

| Hyperparameter | Liveness | Emotion | Face recognition |
|----------------|----------|---------|------------------|
| Backbone | ResNet-18 | EfficientNet-B0 | iResNet / MobileFaceNet |
| Input size | 224 x 224 RGB | 224 x 224 (grey copied to 3 channels) | 64 x 64 RGB, CLAHE |
| Batch size | 32 | 64 | see notebook |
| Learning rate | 1e-4 (AdamW) | 1e-3 | see notebook |
| Epochs | 15 (best 13) | 20 (best 17) | see notebook |

Sources: `backend_core/weights/anti_spoofing/TRAINING_SUMMARY.md`, `backend_core/weights/emotion_detection/model_config.json`, `backend_core/training/face_recognition/02_face_recogition_classication_data_training.ipynb`.

## Results

Test set results of the trained models (threshold fixed on validation data, never refitted on test data).

| Task | Metric | Result | Source |
|------|--------|--------|--------|
| Liveness | ACER / APCER / BPCER | 0.0859 / 0.0413 / 0.1306 | `backend_core/training/anti_spoofing/results/evaluation_results.json` |
| Liveness | AUC / EER | 0.9584 / 0.0797 | same file |
| Emotion | Accuracy / macro F1 | 0.7041 / 0.6862 (7,145 test images) | `backend_core/training/emotion_detection/results/metrics.json` |
| Recognition | Verification AUC | _pending: model not trained yet_ | `Model Outputs/Face Recognition/verification_data/verification_report.json` |

Accuracy alone is misleading for liveness: 95.9% of the test images are spoofs, so a model that always answers "spoof" would reach about 96% accuracy while rejecting every real face. ACER, AUC and EER are therefore the main liveness metrics (ISO/IEC 30107-3).

Figures (confusion matrices, ROC curve, training curves) are in `backend_core/training/<task>/results/`.

## Limitations and Ethical Considerations

- **Bias:** accuracy can vary across age, gender, skin tone, lighting and camera quality, depending on the training data.
- **Emotion recognition:** the model estimates visible facial expressions, not a person's true internal feelings.
- **Spoofing:** liveness detection reduces but does not eliminate presentation attacks, and may perform worse on attack types it was not trained on.
- **Privacy:** facial images are sensitive personal data. Obtain consent, store data securely and follow applicable privacy rules.
- **Intended use:** academic and educational use only, not for surveillance or high-stakes decisions.

## Future Work

- Test against more spoofing attacks (3D masks, high-quality replay)
- Add depth or infrared cues for stronger liveness detection
- Optimise the models for real-time inference on edge devices
- Evaluate fairness across demographic groups

## Use of Generative AI

Generative AI tools were used in this project in accordance with the unit's policy. Tools used and their purposes: _list the tools and what they were used for, for example: Claude, used to help draft documentation and debug code._

## References

- Chen, S, Liu, Y, Gao, X & Han, Z 2018, 'MobileFaceNets: efficient CNNs for accurate real-time face verification on mobile devices', in *Biometric Recognition, CCBR 2018*, Springer, pp. 428-438.
- Deng, J, Guo, J, Xue, N & Zafeiriou, S 2019, 'ArcFace: additive angular margin loss for deep face recognition', in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 4690-4699.
- He, K, Zhang, X, Ren, S & Sun, J 2016, 'Deep residual learning for image recognition', in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pp. 770-778.
- ISO/IEC 2023, *ISO/IEC 30107-3:2023 Information technology: biometric presentation attack detection, part 3: testing and reporting*, International Organization for Standardization, Geneva.
- Schroff, F, Kalenichenko, D & Philbin, J 2015, 'FaceNet: a unified embedding for face recognition and clustering', in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pp. 815-823.
- Tan, M & Le, Q 2019, 'EfficientNet: rethinking model scaling for convolutional neural networks', in *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97, pp. 6105-6114.
- Timoshenko, D, Simonchik, K, Shutov, V, Zhelezneva, P & Grishkin, V 2019, 'Large crowdcollected facial anti-spoofing dataset', in *2019 Computer Science and Information Technologies (CSIT)*, Yerevan, pp. 123-126.
- Viola, P & Jones, M 2001, 'Rapid object detection using a boosted cascade of simple features', in *Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern Recognition*, vol. 1, pp. I-511-I-518.
- Wu, W, Peng, H & Yu, S 2023, 'YuNet: a tiny millisecond-level face detector', *Machine Intelligence Research*, vol. 20, no. 5, pp. 656-665.
- Zuiderveld, K 1994, 'Contrast limited adaptive histogram equalization', in P Heckbert (ed.), *Graphics Gems IV*, Academic Press, San Diego, pp. 474-485.
## License

Specify a licence (for example MIT) or state that the project is for academic use only.

## Contact

**Truong Ngoc Gia Hieu**, Swinburne University of Technology
Email: 105565520@student.swin.edu.au
GitHub: [hieugia090806](https://github.com/hieugia090806)
