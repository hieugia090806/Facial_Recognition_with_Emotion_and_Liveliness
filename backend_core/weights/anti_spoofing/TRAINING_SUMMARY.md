# Anti-Spoofing Training Summary

## Dataset
- Dataset: LCC-FASD
- Original images: 18827
- Processed images: 18827
- Dataset coverage: 100%
- Documented exclusions: 0
- Training images: 8299
- Validation images: 2948
- Test images: 7580
- Classes: spoof and real

## Data Preprocessing
- Original dataset face crops retained.
- Original filenames and split folders preserved.
- Images converted to RGB.
- Processed image size: 256 x 256.
- Model input size: 224 x 224.
- Bilinear resizing.
- ImageNet normalization.
- Training augmentation: horizontal flip.

## Model
- Architecture: ResNet-18
- Training method: Transfer learning
- Fine-tuned layers: layer4 and fc
- Epochs: 15
- Batch size: 32
- Learning rate: 0.0001
- Optimizer: AdamW
- Loss: Class-weighted cross-entropy
- Best epoch: 13
- Selection metric: Validation ACER
- Liveness threshold: 0.7810383439064026

## Validation Results
- APCER: 0.012190
- BPCER: 0.056790
- ACER: 0.034490
- AUC: 0.969850
- EER: 0.054294

## Final Test Results
- Accuracy: 0.955013
- APCER: 0.041288
- BPCER: 0.130573
- ACER: 0.085931
- AUC: 0.958410
- EER: 0.079652

## Checkpoints
- best.pt: Best validation-selected model.
- last.pt: Latest completed training checkpoint.
- Checkpoints contain model and optimizer states.
- Training recovery was verified successfully.

## Verification
- Processed dataset coverage and integrity passed.
- Original dataset paths and filenames preserved.
- Best and last checkpoints loaded successfully.
- Saved validation performance reproduced.
- Test evaluation used the validation-selected threshold.

## Limitations
- Dataset has significant class imbalance.
- Accuracy alone is not a reliable performance measure.
- Predicting every test image as spoof would achieve
  approximately 95.86% accuracy but reject all real faces.
- Training curves indicate possible overfitting.
- Test error rates are higher than validation error rates.
- Training and validation accuracy use different thresholds.
- Metrics are calculated at image level.
- EER is estimated from the ROC curve.
- Subject-level independence has not been independently verified.
- DataLoader worker cleanup errors occurred during training.
  Saved validation performance was subsequently verified
  using single-process data loading.
- Original dataset face crops were retained.
- GUI face-cropping compatibility and real-time webcam
  performance require further testing.
- The model is an academic prototype, not a validated
  production authentication solution.
