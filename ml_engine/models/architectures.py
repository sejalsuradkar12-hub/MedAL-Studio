"""PyTorch medical imaging model architectures, checkpoint I/O, and device resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve torch device from preference ('auto', 'cpu', 'cuda', 'mps')."""
    pref = (device_pref or "auto").lower().strip()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


class _ConvLiteBackbone(nn.Module):
    """Fast lightweight CNN for rapid local training, CPU benchmarks, and committee diversity."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.last_conv = nn.Sequential(
            nn.Conv2d(64, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.last_conv(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


class MedicalClassifier(nn.Module):
    """Unified classifier exposing penultimate embeddings and Grad-CAM target conv layer."""

    def __init__(
        self,
        backbone: str,
        num_classes: int,
        pretrained: bool = False,
        dropout_p: float = 0.25,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower().strip()
        self.num_classes = int(num_classes)
        self.dropout_p = float(dropout_p)

        if self.backbone_name == "conv_lite":
            self.features = _ConvLiteBackbone(embed_dim=128)
            feat_dim = self.features.out_dim
            self._target_layer = self.features.last_conv[0]
        elif self.backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.features = net
            self._target_layer = net.layer4[-1]
        elif self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.features = net
            self._target_layer = net.layer4[-1]
        elif self.backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            feat_dim = net.classifier[1].in_features
            net.classifier = nn.Identity()
            self.features = net
            self._target_layer = net.features[-1]
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.dropout = nn.Dropout(p=self.dropout_p)
        self.classifier = nn.Linear(feat_dim, self.num_classes)

    @property
    def target_conv_layer(self) -> nn.Module:
        return self._target_layer

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        feats = self.features(x)
        if feats.ndim > 2:
            feats = torch.flatten(feats, 1)
        logits = self.classifier(self.dropout(feats))
        if return_features:
            return logits, feats
        return logits


def build_model(
    backbone: str = "resnet18",
    num_classes: int = 2,
    pretrained: bool = False,
    dropout_p: float = 0.25,
    seed: int = 42,
) -> MedicalClassifier:
    """Instantiate a seeded MedicalClassifier."""
    torch.manual_seed(seed)
    return MedicalClassifier(
        backbone=backbone,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_p=dropout_p,
    )


def save_checkpoint(
    model: MedicalClassifier,
    path: str | Path,
    class_names: list[str],
    image_size: int = 128,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist model state dict and architecture metadata to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "backbone": model.backbone_name,
        "num_classes": model.num_classes,
        "dropout_p": model.dropout_p,
        "class_names": list(class_names),
        "image_size": int(image_size),
        "state_dict": model.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, out)


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> tuple[MedicalClassifier, dict[str, Any]]:
    """Restore MedicalClassifier and metadata from checkpoint."""
    dev = device or resolve_device("auto")
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    model = MedicalClassifier(
        backbone=ckpt["backbone"],
        num_classes=int(ckpt["num_classes"]),
        pretrained=False,
        dropout_p=float(ckpt.get("dropout_p", 0.25)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    model.eval()
    return model, ckpt
