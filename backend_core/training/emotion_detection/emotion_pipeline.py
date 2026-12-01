"""Shared emotion pipeline: one preprocessing standard, the model, and the real-time predictor.

The preprocessing notebook writes Data Processed/Emotion Detection with these exact steps,
the training notebook trains on its output, and the GUI uses EmotionPredictor, so every
image goes through the same grey -> 3-channel RGB -> 224x224 -> ImageNet normalisation path.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGE_SIZE = 224                       # team image size (network input)
RESAMPLE = 'bicubic'                   # 48x48 FER faces are upscaled with bicubic interpolation
BLANK_STD = 2.0                        # grey-level std below this = blank image
MEAN = (0.485, 0.456, 0.406)           # ImageNet statistics
STD = (0.229, 0.224, 0.225)
LABELS = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']   # index = class id (folder names, alphabetical)
DISPLAY = {'angry': 'Angry', 'disgusted': 'Disgust', 'fearful': 'Fear', 'happy': 'Happy',
           'neutral': 'Neutral', 'sad': 'Sad', 'surprised': 'Surprise'}


def to_grey(img):
    """PIL image or numpy array (grey, RGB, or BGR with bgr=True handled by caller) -> PIL 'L'."""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    return img.convert('L')


def is_blank(grey):
    return float(np.asarray(grey, dtype=np.float32).std()) < BLANK_STD


def preprocess(img):
    """The one preprocessing standard: grey -> resize to 224x224 (bicubic) -> 3-channel RGB."""
    grey = to_grey(img).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
    return Image.merge('RGB', (grey, grey, grey))


def settings():
    return {'steps': ['convert to greyscale (PIL "L", ITU-R 601 luma)',
                      f'resize to {IMAGE_SIZE}x{IMAGE_SIZE} with {RESAMPLE} interpolation',
                      'replicate the grey channel to 3-channel RGB',
                      'save as PNG (lossless), same file name as the raw image',
                      'at model input: scale to [0, 1] and normalise with ImageNet mean/std'],
            'image_size': IMAGE_SIZE, 'resample': RESAMPLE, 'color': 'RGB (grey replicated x3)',
            'file_format': 'PNG', 'normalize_mean': MEAN, 'normalize_std': STD,
            'blank_rule': f'grey std < {BLANK_STD}', 'labels': LABELS, 'display_names': DISPLAY}


def train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])


def eval_transform():
    # processed images are already 224x224, so evaluation only normalises
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class ImageDataset(torch.utils.data.Dataset):
    """Processed PNGs on disk -> (tensor, class id). Lives here so DataLoader workers can import it."""

    def __init__(self, paths, labels, tf):
        self.paths, self.y, self.tf = list(paths), list(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert('RGB')), self.y[i]


def build_model(arch='efficientnet_b0', pretrained=True, n_classes=len(LABELS)):
    if arch == 'efficientnet_b0':
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    elif arch == 'mobilenet_v3_large':
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    else:
        raise ValueError(arch)
    return m


class EmotionPredictor:
    """Real-time use: face crop in, emotion out (display only; never used for attendance)."""

    def __init__(self, folder, device=None):
        folder = Path(folder)
        self.cfg = json.loads((folder / 'model_config.json').read_text())
        self.labels = json.loads((folder / 'labels.json').read_text())['labels']
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = build_model(self.cfg['arch'], pretrained=False, n_classes=len(self.labels))
        self.model.load_state_dict(torch.load(folder / self.cfg['weights_file'], map_location='cpu'))
        self.model.eval().to(self.device)
        self.tf = eval_transform()

    @torch.no_grad()
    def predict(self, face, bgr=False):
        """face: PIL image or numpy array of a cropped face (grey, RGB, or BGR with bgr=True)."""
        if bgr and isinstance(face, np.ndarray) and face.ndim == 3:
            face = face[..., ::-1]
        x = self.tf(preprocess(face)).unsqueeze(0).to(self.device)
        p = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        i = int(p.argmax())
        return {'label': self.labels[i], 'display': DISPLAY[self.labels[i]], 'confidence': float(p[i]),
                'probs': {l: float(v) for l, v in zip(self.labels, p)}}
