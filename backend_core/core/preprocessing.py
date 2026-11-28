"""Inference preprocessing, one function per model.

Each function reproduces the preprocessing that the deployed model saw during
training. A mismatch here silently lowers accuracy, so every step cites its source:

* Face recognition: ``preprocess_face`` and ``GPUAugment`` in
  ``training/face_recognition/02_face_recogition_classication_data_training.ipynb``
  (RGB, 64 x 64, CLAHE on the LAB lightness channel, per channel mean and std of the
  processed training set, read from ``deploy_config.json``).
* Emotion: ``emotion_pipeline.preprocess`` and ``eval_transform`` in
  ``training/emotion_detection/emotion_pipeline.py`` (grey, 224 x 224 bicubic, grey
  copied to 3 channels, ImageNet normalisation).
* Liveness: ``preprocessing_order`` in ``weights/anti_spoofing/model_config.json``
  (RGB, 256 x 256 bilinear, 224 x 224 bilinear, ImageNet normalisation).
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from .schemas import FaceBox

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_PIL_RESAMPLE = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "nearest": Image.NEAREST,
                 "lanczos": Image.LANCZOS, "area": Image.BOX}


# --------------------------------------------------------------------------- crops
def to_rgb_uint8(image: np.ndarray | Image.Image, bgr: bool = False) -> np.ndarray:
    """Any PIL image or numpy array (grey, RGB, RGBA, or BGR with ``bgr=True``) -> RGB uint8."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if bgr:
        arr = arr[..., ::-1]
    return np.ascontiguousarray(arr)


def crop_face(frame_rgb: np.ndarray, box: FaceBox, margin: float = 0.0, square: bool = True) -> np.ndarray:
    """Crop the face box enlarged by ``margin`` (fraction of the box size) on every side.

    The crop is made square around the box centre (the training crops of all three
    datasets are square or close to square) and padded with edge pixels when it leaves
    the frame, so the face is never stretched.
    """
    h_img, w_img = frame_rgb.shape[:2]
    cx, cy = box.x + box.w / 2.0, box.y + box.h / 2.0
    w = box.w * (1 + 2 * margin)
    h = box.h * (1 + 2 * margin)
    if square:
        w = h = max(w, h)
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    x1, y1 = int(round(cx + w / 2)), int(round(cy + h / 2))
    pad = max(0, -x0, -y0, x1 - w_img, y1 - h_img)
    if pad:
        frame_rgb = cv2.copyMakeBorder(frame_rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return np.ascontiguousarray(frame_rgb[y0:y1, x0:x1])


# --------------------------------------------------------------------------- helpers
def apply_clahe_lab(rgb: np.ndarray, clip_limit: float = 2.0, tile_grid: Sequence[int] = (4, 4)) -> np.ndarray:
    """Contrast limited adaptive histogram equalisation (Zuiderveld 1994) on the LAB lightness channel."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(int(t) for t in tile_grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def normalise_to_chw(rgb: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """uint8 HWC -> float32 CHW, scaled to [0, 1] then standardised per channel."""
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


# --------------------------------------------------------------------------- per model
def preprocess_recognition(face_rgb: np.ndarray, img_size: int, mean: Sequence[float], std: Sequence[float],
                           clahe: dict | None = None) -> np.ndarray:
    """Face recognition input: RGB crop -> img_size (INTER_AREA when shrinking, INTER_CUBIC when
    enlarging) -> CLAHE on LAB lightness -> standardise. Returns float32 (3, img_size, img_size)."""
    rgb = to_rgb_uint8(face_rgb)
    if rgb.shape[:2] != (img_size, img_size):
        interp = cv2.INTER_AREA if rgb.shape[0] > img_size else cv2.INTER_CUBIC
        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=interp)
    clahe = clahe or {}
    if clahe.get("apply", True):
        rgb = apply_clahe_lab(rgb, clahe.get("clip_limit", 2.0), clahe.get("tile_grid", (4, 4)))
    return normalise_to_chw(rgb, mean, std)


def preprocess_emotion(face_rgb: np.ndarray, input_size: int = 224, resample: str = "bicubic",
                       apply_clahe: bool = False) -> np.ndarray:
    """Emotion input: grey (ITU-R 601 luma, PIL 'L') -> input_size (bicubic) -> grey copied to 3
    channels -> ImageNet normalisation. Returns float32 (3, input_size, input_size)."""
    grey = Image.fromarray(to_rgb_uint8(face_rgb)).convert("L")
    if apply_clahe:
        grey = Image.fromarray(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(np.asarray(grey)))
    grey = grey.resize((input_size, input_size), _PIL_RESAMPLE[resample])
    rgb = np.asarray(Image.merge("RGB", (grey, grey, grey)), dtype=np.uint8)
    return normalise_to_chw(rgb, IMAGENET_MEAN, IMAGENET_STD)


def preprocess_liveness(face_rgb: np.ndarray, processed_size: Sequence[int] = (256, 256),
                        input_size: Sequence[int] = (224, 224), interpolation: str = "bilinear",
                        mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD,
                        resize_backend: str = "pil") -> np.ndarray:
    """Liveness input: RGB -> processed_size (bilinear) -> input_size (bilinear) -> ImageNet
    normalisation, in the order listed in ``model_config.json``. Colour, contrast and
    sharpness are kept, because they carry the liveness cues (EDA anti-spoofing, Section 4).

    The model was trained with ``torchvision.transforms.Resize``. ``resize_backend`` says where
    that resize ran, because the two give slightly different pixels (logits differ by up to about 0.6):

    * ``"pil"`` (default): Resize applied to the PIL image, before ``ToTensor``. torchvision then
      calls PIL's bilinear resize, so this path is identical to training (tested: difference 0.0).
    * ``"tensor"``: Resize applied after ``ToTensor``, with antialiasing (torchvision >= 0.17 default).
    """
    rgb = to_rgb_uint8(face_rgb)
    if resize_backend == "pil":
        img = Image.fromarray(rgb)
        resample = _PIL_RESAMPLE[interpolation]
        img = img.resize((int(processed_size[1]), int(processed_size[0])), resample)
        img = img.resize((int(input_size[1]), int(input_size[0])), resample)
        return normalise_to_chw(np.asarray(img, dtype=np.uint8), mean, std)
    if resize_backend == "tensor":
        import torch
        import torch.nn.functional as tf
        x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        mode = {"bilinear": "bilinear", "bicubic": "bicubic"}[interpolation]
        x = tf.interpolate(x, size=tuple(int(v) for v in processed_size), mode=mode, align_corners=False, antialias=True)
        x = tf.interpolate(x, size=tuple(int(v) for v in input_size), mode=mode, align_corners=False, antialias=True)
        x = (x[0] - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
        return np.ascontiguousarray(x.numpy().astype(np.float32))
    raise ValueError(f"unknown resize_backend: {resize_backend}")
