# Emotion training summary

- Data: 25,134 train / 2,810 validation (from processed train/) / 7,145 test (processed test/), verified against the preprocessing manifest.
- Model: efficientnet_b0 (ImageNet init, fully fine-tuned), input 224x224; 20 epochs run, best epoch 17 by validation macro-F1.
- Validation: accuracy 71.25%, macro-F1 0.6990.
- Test: accuracy 70.41%, macro-F1 0.6862.
- Checkpoints: Model Outputs/Emotion Detection/training/checkpoints/best.pt and last.pt.
- Export: Model Outputs/Emotion Detection/emotion_model/ and emotion_model.zip (also downloaded).