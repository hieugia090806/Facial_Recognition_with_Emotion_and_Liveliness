"""MiniFASNet webcam inference using the reference detector and portrait input.

minifasnet_dir points to a trusted Silent-Face-Anti-Spoofing checkout.
See frontend_gui/web/README.md for setup and the tested upstream revision.
"""
import importlib.util
import math

import cv2
import numpy as np
import torch

from .schemas import LivenessResult


def _load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def portrait_view(rgb, box):
    """Fit a 3:4 window around the selected subject, without stretching pixels."""
    height, width = rgb.shape[:2]
    unit = min(width // 3, height // 4)
    w, h = 3 * unit, 4 * unit
    x = min(max(0, int(box.x + box.w / 2 - w / 2)), width - w)
    y = min(max(0, int(box.y + box.h / 2 - h / 2)), height - h)
    return rgb[y:y + h, x:x + w], (box.x - x, box.y - y, box.w, box.h)


class WebcamLiveness:
    threshold = 0.5

    def __init__(self, root):
        if not hasattr(cv2.dnn, "readNetFromCaffe"):
            raise RuntimeError("MiniFASNet requires OpenCV 4.x with the Caffe reader.")
        resources = root / "resources"
        detector = resources / "detection_model"
        self.net = cv2.dnn.readNetFromCaffe(str(detector / "deploy.prototxt"),
                                            str(detector / "Widerface-RetinaFace.caffemodel"))
        self.cropper = _load_module(root / "src/generate_patches.py").CropImage()
        networks = _load_module(root / "src/model_lib/MiniFASNet.py")
        self.models = []
        for scale, factory, filename in [
            (2.7, networks.MiniFASNetV2, "2.7_80x80_MiniFASNetV2.pth"),
            (4.0, networks.MiniFASNetV1SE, "4_0_0_80x80_MiniFASNetV1SE.pth"),
        ]:
            model = factory(conv6_kernel=(5, 5))
            state = torch.load(resources / "anti_spoof_models" / filename, map_location="cpu", weights_only=True)
            model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
            self.models.append((scale, model.eval()))

    def _subject_box(self, bgr, subject):
        height, width = bgr.shape[:2]
        small = bgr
        if height * width >= 192 * 192:
            aspect = math.sqrt(width / height)
            small = cv2.resize(bgr, (int(192 * aspect), int(192 / aspect)))
        self.net.setInput(cv2.dnn.blobFromImage(small, mean=(104, 117, 123)))
        rows = self.net.forward().reshape(-1, 7)
        x, y, w, h = subject
        best_box = None
        best_overlap = 0.5
        for detection in rows[rows[:, 2] >= 0.6]:
            left, top, right, bottom = detection[3:7] * [width, height, width, height]
            bw, bh = int(right - left + 1), int(bottom - top + 1)
            overlap = max(0, min(x + w, right) - max(x, left)) * max(0, min(y + h, bottom) - max(y, top))
            iou = overlap / max(1, w * h + bw * bh - overlap)
            if iou >= best_overlap:
                best_box, best_overlap = (int(left), int(top), bw, bh), iou
        return best_box

    @torch.inference_mode()
    def predict_frame(self, rgb, box):
        view, subject = portrait_view(rgb, box)
        bgr = cv2.cvtColor(view, cv2.COLOR_RGB2BGR)
        native_box = self._subject_box(bgr, subject)
        if native_box is None:
            return LivenessResult(False, 0.0, self.threshold)
        scores = []
        for scale, model in self.models:
            patch = self.cropper.crop(bgr, native_box, scale, 80, 80)
            tensor = torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1))).float()
            scores.append(model(tensor[None]).softmax(dim=1)[0, 1].item())
        score = sum(scores) / len(scores)
        return LivenessResult(score >= self.threshold, score, self.threshold)
