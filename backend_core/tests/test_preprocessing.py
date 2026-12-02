import numpy as np
import pytest
from PIL import Image

from backend_core.core.preprocessing import (IMAGENET_MEAN, IMAGENET_STD, apply_clahe_lab, crop_face, preprocess_emotion,
                                             preprocess_liveness, preprocess_recognition, to_rgb_uint8)
from backend_core.core.schemas import FaceBox


def test_to_rgb_handles_grey_bgr_and_rgba():
    grey = np.full((10, 12), 7, np.uint8)
    assert to_rgb_uint8(grey).shape == (10, 12, 3)
    bgr = np.zeros((4, 4, 3), np.uint8); bgr[..., 0] = 255
    assert to_rgb_uint8(bgr, bgr=True)[0, 0].tolist() == [0, 0, 255]
    assert to_rgb_uint8(np.zeros((4, 4, 4), np.uint8)).shape == (4, 4, 3)


def test_crop_is_square_and_padded_at_the_border():
    img = np.arange(100 * 80 * 3, dtype=np.uint8).reshape(100, 80, 3)
    crop = crop_face(img, FaceBox(60, 70, 30, 20), margin=0.5)
    assert crop.shape[0] == crop.shape[1] == 60


def test_recognition_matches_training_recipe():
    """64x64, CLAHE on LAB lightness, standardised with the stored mean and std (training notebook)."""
    rgb = np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    mean, std = [0.5, 0.4, 0.3], [0.2, 0.2, 0.2]
    out = preprocess_recognition(rgb, 64, mean, std)
    import cv2
    ref = apply_clahe_lab(cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA))
    ref = ((ref / 255.0 - mean) / std).transpose(2, 0, 1)
    assert out.shape == (3, 64, 64) and out.dtype == np.float32
    np.testing.assert_allclose(out, ref, atol=1e-5)


def test_emotion_matches_emotion_pipeline():
    """grey -> 224 bicubic -> 3 identical channels -> ImageNet normalisation (emotion_pipeline.py)."""
    rgb = np.random.default_rng(0).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    out = preprocess_emotion(rgb)
    grey = np.asarray(Image.fromarray(rgb).convert("L").resize((224, 224), Image.BICUBIC), np.float32) / 255.0
    for c in range(3):
        np.testing.assert_allclose(out[c], (grey - IMAGENET_MEAN[c]) / IMAGENET_STD[c], atol=1e-5)


def test_liveness_resizes_twice_and_keeps_colour():
    rgb = np.zeros((300, 200, 3), np.uint8); rgb[..., 0] = 200
    out = preprocess_liveness(rgb)
    assert out.shape == (3, 224, 224)
    assert out[0].mean() > out[1].mean()          # red stays red: no greyscale, no CLAHE


def test_liveness_resize_matches_torchvision_both_ways():
    """Training used torchvision.transforms.Resize; both placements are reproduced exactly."""
    import torch
    import torchvision.transforms as T
    import torchvision.transforms.functional as F
    rgb = np.random.default_rng(5).integers(0, 256, (311, 287, 3), dtype=np.uint8)
    img = Image.fromarray(rgb)
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    on_pil = norm(T.ToTensor()(T.Resize((224, 224))(T.Resize((256, 256))(img)))).numpy()
    np.testing.assert_allclose(preprocess_liveness(rgb, resize_backend="pil"), on_pil, atol=1e-6)
    t = T.ToTensor()(img)
    on_tensor = norm(F.resize(F.resize(t, [256, 256], antialias=True), [224, 224], antialias=True)).numpy()
    np.testing.assert_allclose(preprocess_liveness(rgb, resize_backend="tensor"), on_tensor, atol=1e-5)

@pytest.mark.parametrize("shape,xy", [((720, 1280), (970, 480)), ((1280, 720), (150, 1000)),
                                       ((640, 480), (20, 10)), ((511, 511), (0, 0))])
def test_portrait_view_preserves_pixels_and_subject_coordinates(shape, xy):
    from backend_core.core.schemas import FaceBox
    from backend_core.core.webcam_liveness import portrait_view
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    x, y = xy
    rgb[y, x] = [11, 42, 107]
    view, (local_x, local_y, w, h) = portrait_view(rgb, FaceBox(x, y, 60, 80))
    assert view.shape[1] * 4 == view.shape[0] * 3
    assert (w, h) == (60, 80)
    assert view[local_y, local_x].tolist() == [11, 42, 107]
