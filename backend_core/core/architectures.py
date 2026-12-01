"""Network architectures of the three team trained models.

The face embedding backbones (iResNet and MobileFaceNet) are copied **verbatim** from
``training/face_recognition/02_face_recogition_classication_data_training.ipynb`` so that a
checkpoint saved by the notebook loads here with ``strict=True``. Do not edit them without
retraining. The emotion and liveness networks are the torchvision models used by the
team, with the classification head rebuilt to match the saved checkpoint.

References: Deng et al. (2019) ArcFace; Duta et al. (2020) Improved residual networks;
Chen et al. (2018) MobileFaceNets; Sandler et al. (2018) MobileNetV2; He et al. (2016) ResNet;
Tan and Le (2019) EfficientNet.
"""
from __future__ import annotations

import re

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# R1: two CNN backbones that map a 64x64 face to a compact 512-d embedding
#   (1) iResNet      : deep "improved ResNet", the ArcFace backbone (accuracy first)
#   (2) MobileFaceNet: light mobile network made for faces (speed first, good for a webcam GUI)
# ---------------------------------------------------------------------------
ARCH_LAYERS = {"iresnet18": [2, 2, 2, 2], "iresnet34": [3, 4, 6, 3], "iresnet50": [3, 4, 14, 3]}

class IRBlock(nn.Module):
    """Improved residual block BN-Conv-BN-PReLU-Conv-BN (Duta et al., 2020; used by ArcFace)."""
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c_in)                              # normalise the input of the block
        self.conv1 = nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False)     # first 3x3 conv keeps the resolution
        self.bn2 = nn.BatchNorm2d(c_out)
        self.prelu = nn.PReLU(c_out)                                 # learnable leaky ReLU
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride, 1, bias=False)  # second 3x3 conv may halve the resolution
        self.bn3 = nn.BatchNorm2d(c_out)
        # shortcut: identity if shapes match, else a 1x1 conv to match channels / resolution
        self.shortcut = (nn.Identity() if stride == 1 and c_in == c_out else
                         nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)))

    def forward(self, x):
        out = self.conv1(self.bn1(x))
        out = self.prelu(self.bn2(out))
        out = self.bn3(self.conv2(out))
        return out + self.shortcut(x)                                # residual connection

class FaceEmbeddingNet(nn.Module):
    """Backbone 1: iResNet + 'BN-Dropout-FC-BN' embedding head (Deng et al., 2019). Output: 512-d embedding."""
    def __init__(self, arch="iresnet34", img_size=64, emb_dim=512, dropout=0.2):
        super().__init__()
        assert img_size % 16 == 0, "image size must be divisible by 16"
        self.arch, self.emb_dim = arch, emb_dim
        # stem: one 3x3 conv at full 64x64 resolution
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64))
        blocks, c_in = [], 64
        for width, n in zip([64, 128, 256, 512], ARCH_LAYERS[arch]):  # 4 stages, first block of each halves the size
            for i in range(n):
                blocks.append(IRBlock(c_in, width, stride=2 if i == 0 else 1)); c_in = width
        self.body = nn.Sequential(*blocks)                           # 64 -> 32 -> 16 -> 8 -> 4
        self.n_early_blocks = sum(ARCH_LAYERS[arch][:2])             # blocks of stages 1-2 (frozen in triplet fine-tuning)
        fm = img_size // 16                                          # final feature-map size (4 for 64x64 input)
        self.bn_out = nn.BatchNorm2d(512)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512 * fm * fm, emb_dim)                  # flatten (keeps WHERE features are) -> 512-d
        self.features = nn.BatchNorm1d(emb_dim)                      # final BN = the face embedding
        for m in self.modules():                                     # He initialisation for convs
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def early_modules(self):
        """Low-level layers (edges, textures) that can stay frozen when fine-tuning with triplet loss."""
        return [self.stem, *self.body[:self.n_early_blocks]]

    def forward(self, x):
        x = self.body(self.stem(x))                                  # (B, 512, 4, 4)
        x = self.dropout(torch.flatten(self.bn_out(x), 1))           # (B, 8192)
        return self.features(self.fc(x))                             # (B, 512) embedding

class ConvBNPReLU(nn.Sequential):
    """Conv -> BN -> (optional) PReLU, the basic unit of MobileFaceNet."""
    def __init__(self, c_in, c_out, k, s, p, groups=1, act=True):
        layers = [nn.Conv2d(c_in, c_out, k, s, p, groups=groups, bias=False), nn.BatchNorm2d(c_out)]
        if act:
            layers.append(nn.PReLU(c_out))
        super().__init__(*layers)

class MobileBottleneck(nn.Module):
    """Inverted residual bottleneck (Sandler et al., 2018): expand 1x1 -> depthwise 3x3 -> linear 1x1."""
    def __init__(self, c_in, c_out, stride, expansion):
        super().__init__()
        hidden = c_in * expansion
        self.use_res = stride == 1 and c_in == c_out                 # residual only when shapes match
        self.block = nn.Sequential(
            ConvBNPReLU(c_in, hidden, 1, 1, 0),                      # expand channels
            ConvBNPReLU(hidden, hidden, 3, stride, 1, groups=hidden),  # depthwise conv (one filter per channel)
            ConvBNPReLU(hidden, c_out, 1, 1, 0, act=False))          # linear projection back down

    def forward(self, x):
        return x + self.block(x) if self.use_res else self.block(x)

class MobileFaceNet(nn.Module):
    """Backbone 2: MobileFaceNet (Chen et al., 2018), adapted to 64x64 input. About 1 M parameters.
    The global depthwise convolution (GDC) replaces average pooling, so each face region keeps its own weight."""
    # (expansion t, channels c, repeats n, stride s); the first stage keeps 32x32 because the
    # depthwise layer before it already halves the 64x64 input (the paper does this with its stem at 112x112)
    SETTINGS = [(2, 64, 5, 1), (4, 128, 1, 2), (2, 128, 6, 1), (4, 128, 1, 2), (2, 128, 2, 1)]

    def __init__(self, arch="mobilefacenet", img_size=64, emb_dim=512, dropout=0.0):
        super().__init__()
        self.arch, self.emb_dim = arch, emb_dim
        self.stem = ConvBNPReLU(3, 64, 3, 1, 1)                      # full 64x64 resolution for the first conv
        self.dw = ConvBNPReLU(64, 64, 3, 2, 1, groups=64)            # depthwise conv, 64x64 -> 32x32
        blocks, c_in = [], 64
        for t, c, n, s in self.SETTINGS:                             # 32 -> 16 -> 8
            for i in range(n):
                blocks.append(MobileBottleneck(c_in, c, s if i == 0 else 1, t)); c_in = c
        self.body = nn.Sequential(*blocks)
        self.n_early_blocks = self.SETTINGS[0][2]                    # first stage (frozen in triplet fine-tuning)
        fm = img_size // 8                                           # final feature-map size (8 for 64x64 input)
        self.conv_out = ConvBNPReLU(128, 512, 1, 1, 0)
        self.gdc = ConvBNPReLU(512, 512, fm, 1, 0, groups=512, act=False)   # global depthwise conv -> 1x1
        self.fc = nn.Conv2d(512, emb_dim, 1, bias=False)             # linear 1x1 conv = embedding layer
        self.features = nn.BatchNorm1d(emb_dim)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def early_modules(self):
        return [self.stem, self.dw, *self.body[:self.n_early_blocks]]

    def forward(self, x):
        x = self.body(self.dw(self.stem(x)))                         # (B, 128, 8, 8)
        x = self.gdc(self.conv_out(x))                               # (B, 512, 1, 1)
        return self.features(torch.flatten(self.fc(x), 1))           # (B, 512) embedding

def build_backbone(arch, img_size=64, emb_dim=512, dropout=0.2):
    """Factory: return the backbone that matches the architecture name."""
    if arch == "mobilefacenet":
        return MobileFaceNet(arch, img_size, emb_dim)
    return FaceEmbeddingNet(arch, img_size, emb_dim, dropout)


class SoftmaxFaceClassifier(nn.Module):
    """Closed-set classifier used in training. The embedding is the layer right before the softmax."""
    def __init__(self, num_classes, **kw):
        super().__init__()
        self.backbone = build_backbone(**kw)
        self.head = nn.Linear(kw.get("emb_dim", 512), num_classes)

    def forward(self, x):
        emb = self.backbone(x)
        return self.head(emb), emb


# ---------------------------------------------------------------------------
# Emotion and liveness classifiers (torchvision backbones, heads rebuilt from the checkpoint)
# ---------------------------------------------------------------------------
def build_emotion_model(arch: str = "efficientnet_b0", n_classes: int = 7) -> nn.Module:
    """Same construction as ``emotion_pipeline.build_model`` (weights come from the checkpoint)."""
    from torchvision import models
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    else:
        raise ValueError(f"unknown emotion architecture: {arch}")
    return m


def strip_prefix(state_dict: dict, prefixes=("module.", "_orig_mod.", "model.")) -> dict:
    """Remove wrappers added by DataParallel, torch.compile or a parent module."""
    out = {}
    for k, v in state_dict.items():
        for p in prefixes:
            if k.startswith(p):
                k = k[len(p):]
        out[k] = v
    return out


def build_liveness_model(arch: str, num_classes: int, state_dict: dict) -> nn.Module:
    """torchvision ResNet whose ``fc`` head is rebuilt from the checkpoint keys.

    The head may be a single ``nn.Linear`` (keys ``fc.weight``) or an ``nn.Sequential`` such as
    Dropout then Linear (keys ``fc.1.weight``). Reading the keys makes the loader work for
    either choice without access to the training notebook.
    """
    from torchvision import models
    builders = {"resnet18": models.resnet18, "resnet34": models.resnet34, "resnet50": models.resnet50}
    if arch not in builders:
        raise ValueError(f"unknown liveness architecture: {arch}")
    m = builders[arch](weights=None)
    if "fc.weight" in state_dict:
        out_f, in_f = state_dict["fc.weight"].shape
        m.fc = nn.Linear(in_f, out_f)
    else:
        m.fc = _sequential_head_from_keys(state_dict)
    last = m.fc if isinstance(m.fc, nn.Linear) else [l for l in m.fc if isinstance(l, nn.Linear)][-1]
    if last.out_features != num_classes:
        raise ValueError(f"checkpoint head has {last.out_features} outputs, config says {num_classes}")
    return m


def _sequential_head_from_keys(state_dict: dict) -> nn.Sequential:
    """Rebuild ``nn.Sequential`` heads such as [Dropout, Linear] or [Linear, ReLU, Dropout, Linear].

    Layers without parameters do not appear in the state dict. A gap before the first
    Linear is a Dropout (identity at inference); a gap between two Linear layers is taken
    as ReLU followed by Dropout, the usual pattern, so the hidden layer stays non linear.
    """
    pat = re.compile(r"^fc\.(\d+)\.weight$")
    param_idx = sorted(int(pat.match(k).group(1)) for k in state_dict if pat.match(k))
    if not param_idx:
        raise KeyError("checkpoint has no fc head")
    layers, relu_added = [], False
    for i in range(max(param_idx) + 1):
        w = state_dict.get(f"fc.{i}.weight")
        if w is not None:
            layers.append(nn.Linear(w.shape[1], w.shape[0]) if w.ndim == 2 else nn.BatchNorm1d(w.shape[0]))
            relu_added = False
        elif any(j < i for j in param_idx) and not relu_added:
            layers.append(nn.ReLU(inplace=True)); relu_added = True
        else:
            layers.append(nn.Dropout(0.0))
    return nn.Sequential(*layers)
