# Face Recognition: Training Summary

Deployed model: **iResNet-34 trained with triplet loss, compared with cosine similarity**
(`face_embedder_best.pt` + `deploy_config.json`, exported by
`training/face_recognition/02_face_recogition_verification_data_training.ipynb` on 30/11/2026).

## Data
- Kaggle classification data: 4,000 identities; 380,470 training images used for training, 8,003 validation, 8,000 test
  images (100 % of each processing manifest).
- Verification data: all 69,101 processed images embedded by every model (coverage 100 %).
- Preprocessing (identical in training and in `core/preprocessing.py`, tested with a maximum difference of 0.0):
  RGB face crop -> 64 x 64 (INTER_AREA when shrinking, INTER_CUBIC when enlarging) -> CLAHE on LAB lightness
  (clip 2.0, tiles 4 x 4) -> /255 -> (x - mean) / std with train_data statistics -> embedding = mean of the image and
  its mirror.

## Models compared (2 backbones x 2 approaches x 2 metrics)
| Backbone | Parameters | Softmax (classification) best epoch | Triplet (metric learning) best epoch |
|---|---|---|---|
| iResNet-34 | 27.5 M | 29 | 25 |
| MobileFaceNet | 3.3 M | 44 | 24 |

Softmax: 30 epochs (+ extra rounds), label smoothing 0.1, SGD Nesterov, warm up and cosine schedule, batch 256,
512-d embedding. Triplet: 10 epochs (+ extra rounds), margin 0.3, P 64 identities x K 4 images, initialised from our
softmax model with early layers frozen. Trained on an RTX 3060 (bf16), 6 h 51 min.

## Results on test_data trial pairs (4,000 same person + 4,000 different people)
Threshold fitted on val_data pairs only (Youden's J), never refitted on test.

| Model | Metric | AUC | TAR @ FAR 1 % | Accuracy at val threshold |
|---|---|---|---|---|
| **iResNet-34 triplet** | **cosine** | **0.9904** | **0.9155** | **0.9621** |
| MobileFaceNet triplet | cosine | 0.9867 | 0.8385 | 0.9470 |
| iResNet-34 triplet | Euclidean | 0.9834 | 0.7705 | 0.9349 |
| iResNet-34 softmax | cosine | 0.9822 | 0.8432 | 0.9442 |
| MobileFaceNet softmax | cosine | 0.9666 | 0.7442 | 0.9121 |
| MobileFaceNet triplet | Euclidean | 0.9564 | 0.6912 | 0.8931 |
| iResNet-34 softmax | Euclidean | 0.8816 | 0.5648 | 0.8202 |
| MobileFaceNet softmax | Euclidean | 0.7935 | 0.3928 | 0.7392 |

Closed-set top 1 on test (softmax layer): iResNet-34 0.9180, MobileFaceNet 0.9000.

Deployed decision rule: same person if cosine similarity >= **0.1973**.

## Observations for the report
- Triplet beats softmax for both backbones, and cosine beats Euclidean in every case. The gap is large for softmax
  embeddings (not length normalised, so the vector norm disturbs the Euclidean distance) and small for triplet
  embeddings (trained on L2 normalised vectors).
- MobileFaceNet is about 20 times smaller and only 0.004 AUC behind with triplet + cosine: the fallback if the
  webcam pipeline is too slow.
- `verification_pairs_val.txt` is not in our copy of the dataset: trials were built from the processed test_data,
  which was never used for training or for choosing the threshold.
- The 9 "gallery/probe accuracy" numbers below 80 % measure 1-image-per-identity identification among 4,000 people,
  a harder task than the verification required by the brief.

## Evidence
`training/face_recognition/results/` (auc_summary.csv, roc_verification.png, score_distributions.png,
verification_report.json, coverage files), the two training notebooks with their outputs, and
`tests/test_recognizer_real.py` (strict loading, preprocessing equal to training, mirror invariance).
