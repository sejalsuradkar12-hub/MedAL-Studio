"""PyTorch medical image training pipeline supporting class weighting, GPU/CPU, and committee ensembles."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml_engine.evaluation.metrics import compute_classification_metrics
from ml_engine.models.architectures import (
    MedicalClassifier,
    build_model,
    resolve_device,
    save_checkpoint,
)


class MedicalImageDataset(Dataset):
    """Lightweight disk-backed image dataset for training and evaluation."""

    def __init__(
        self,
        samples: list[tuple[str, int]],
        image_size: int = 128,
        augment: bool = False,
    ) -> None:
        self.samples = samples
        ops = []
        if augment:
            ops.extend(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=10),
                    transforms.ColorJitter(brightness=0.1, contrast=0.1),
                ]
            )
        else:
            ops.append(transforms.Resize((image_size, image_size)))
        ops.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.transform = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, int(label)


@dataclass
class TrainingConfig:
    backbone: str = "resnet18"
    pretrained: bool = False
    image_size: int = 128
    epochs: int = 8
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    dropout_p: float = 0.25
    use_class_weights: bool = True
    device_pref: str = "auto"
    seed: int = 42
    train_committee: bool = True
    committee_size: int = 3
    committee_epochs: int = 5


@dataclass
class TrainingResult:
    checkpoint_path: str
    committee_paths: list[str]
    epochs_completed: int
    train_losses: list[float]
    val_losses: list[float]
    val_accuracies: list[float]
    val_metrics: dict
    test_metrics: dict | None
    duration_seconds: float
    device_used: str
    logs: list[str] = field(default_factory=list)


def _compute_class_weights(
    samples: list[tuple[str, int]], num_classes: int, device: torch.device
) -> torch.Tensor | None:
    if not samples or num_classes <= 1:
        return None
    counts = np.bincount([lbl for _, lbl in samples], minlength=num_classes).astype(np.float32)
    counts = np.where(counts > 0, counts, 1.0)
    weights = np.sum(counts) / (num_classes * counts)
    weights = np.clip(weights, 0.25, 5.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _evaluate_loader(
    model: MedicalClassifier,
    loader: DataLoader | None,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
) -> tuple[float, dict]:
    if loader is None or len(loader.dataset) == 0:
        return 0.0, compute_classification_metrics([], np.empty((0, len(class_names))), class_names)

    model.eval()
    total_loss = 0.0
    total_n = 0
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            probs = torch.softmax(logits, dim=1)
            total_loss += float(loss.item()) * xb.size(0)
            total_n += xb.size(0)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(yb.cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    avg_loss = total_loss / max(1, total_n)
    metrics = compute_classification_metrics(labels_arr, probs_arr, class_names)
    return avg_loss, metrics


def train_medical_model(
    train_samples: list[tuple[str, int]],
    val_samples: list[tuple[str, int]],
    test_samples: list[tuple[str, int]] | None,
    class_names: list[str],
    output_dir: str | Path,
    config: TrainingConfig | None = None,
    progress_callback: Callable[[int, int, dict], None] | None = None,
) -> TrainingResult:
    """
    Train primary medical classifier + optional diverse QBC committee checkpoints.
    Strictly preserves separation of train_samples, val_samples, and untouched test_samples.
    """
    cfg = config or TrainingConfig()
    if len(train_samples) < 2:
        raise ValueError("Need at least 2 verified training samples to train a model.")

    t0 = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = resolve_device(cfg.device_pref)
    num_classes = len(class_names)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = MedicalImageDataset(train_samples, image_size=cfg.image_size, augment=True)
    val_ds = MedicalImageDataset(val_samples, image_size=cfg.image_size, augment=False)
    train_loader = DataLoader(
        train_ds, batch_size=min(cfg.batch_size, len(train_ds)), shuffle=True, num_workers=0
    )
    val_loader = (
        DataLoader(val_ds, batch_size=min(cfg.batch_size, max(1, len(val_ds))), shuffle=False)
        if len(val_ds) > 0
        else None
    )
    test_loader = None
    if test_samples:
        test_ds = MedicalImageDataset(test_samples, image_size=cfg.image_size, augment=False)
        if len(test_ds) > 0:
            test_loader = DataLoader(
                test_ds, batch_size=min(cfg.batch_size, len(test_ds)), shuffle=False
            )

    model = build_model(
        backbone=cfg.backbone,
        num_classes=num_classes,
        pretrained=cfg.pretrained,
        dropout_p=cfg.dropout_p,
        seed=cfg.seed,
    ).to(device)

    cls_weights = (
        _compute_class_weights(train_samples, num_classes, device)
        if cfg.use_class_weights
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=cls_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs)
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    val_accuracies: list[float] = []
    logs: list[str] = [
        f"Training {cfg.backbone} on {device} | train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples or [])}"
    ]

    best_score = -1.0
    best_state = None
    ckpt_path = out_dir / "model_primary.pt"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)
        scheduler.step()

        ep_train_loss = running_loss / max(1, n_seen)
        ep_val_loss, ep_val_metrics = _evaluate_loader(
            model, val_loader if val_loader is not None else train_loader, criterion, device, class_names
        )
        ep_val_acc = float(ep_val_metrics["accuracy"])
        ep_val_f1 = float(ep_val_metrics["macro_f1"])

        train_losses.append(round(ep_train_loss, 4))
        val_losses.append(round(ep_val_loss, 4))
        val_accuracies.append(round(ep_val_acc, 4))
        logs.append(
            f"Epoch {epoch}/{cfg.epochs} | train_loss={ep_train_loss:.4f} | val_loss={ep_val_loss:.4f} | val_acc={ep_val_acc:.4f} | val_f1={ep_val_f1:.4f}"
        )

        sel_score = 0.5 * ep_val_acc + 0.5 * ep_val_f1
        if sel_score >= best_score or best_state is None:
            best_score = sel_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if progress_callback is not None:
            progress_callback(
                epoch,
                cfg.epochs,
                {
                    "train_loss": round(ep_train_loss, 4),
                    "val_loss": round(ep_val_loss, 4),
                    "val_accuracy": round(ep_val_acc, 4),
                    "val_f1": round(ep_val_f1, 4),
                },
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    _, final_val_metrics = _evaluate_loader(
        model, val_loader if val_loader is not None else train_loader, criterion, device, class_names
    )
    final_test_metrics = None
    if test_loader is not None:
        _, final_test_metrics = _evaluate_loader(model, test_loader, criterion, device, class_names)

    save_checkpoint(
        model,
        ckpt_path,
        class_names=class_names,
        image_size=cfg.image_size,
        extra={"val_metrics": final_val_metrics, "test_metrics": final_test_metrics},
    )

    # Train diverse Query-by-Committee models (different seeds + bootstrap/subsets + architectures)
    committee_paths: list[str] = []
    if cfg.train_committee and cfg.committee_size >= 2:
        # Use primary model + diverse committee backbones/subsamples
        committee_backbones = [cfg.backbone, "conv_lite", "efficientnet_b0"]
        rng = np.random.default_rng(cfg.seed + 100)
        for m_idx in range(cfg.committee_size):
            c_backbone = (
                cfg.backbone
                if cfg.backbone == "conv_lite"
                else committee_backbones[m_idx % len(committee_backbones)]
            )
            c_seed = cfg.seed + 101 * (m_idx + 1)
            # Subsample 85% with replacement for genuine bagging diversity
            n_sub = max(2, int(round(len(train_samples) * 0.85)))
            chosen = rng.choice(len(train_samples), size=n_sub, replace=True)
            sub_samples = [train_samples[int(i)] for i in chosen]
            sub_ds = MedicalImageDataset(sub_samples, image_size=cfg.image_size, augment=True)
            sub_loader = DataLoader(
                sub_ds, batch_size=min(cfg.batch_size, len(sub_ds)), shuffle=True, num_workers=0
            )
            c_model = build_model(
                backbone=c_backbone,
                num_classes=num_classes,
                pretrained=False,
                dropout_p=cfg.dropout_p,
                seed=c_seed,
            ).to(device)
            c_opt = torch.optim.AdamW(
                c_model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
            c_crit = nn.CrossEntropyLoss(weight=cls_weights)
            c_model.train()
            for _ in range(max(1, cfg.committee_epochs)):
                for xb, yb in sub_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    c_opt.zero_grad(set_to_none=True)
                    loss = c_crit(c_model(xb), yb)
                    loss.backward()
                    c_opt.step()
            c_path = out_dir / f"committee_{m_idx}.pt"
            save_checkpoint(
                c_model,
                c_path,
                class_names=class_names,
                image_size=cfg.image_size,
                extra={"committee_index": m_idx, "backbone": c_backbone},
            )
            committee_paths.append(str(c_path))
        logs.append(f"Trained {len(committee_paths)} QBC committee models.")

    duration = time.perf_counter() - t0
    return TrainingResult(
        checkpoint_path=str(ckpt_path),
        committee_paths=committee_paths,
        epochs_completed=cfg.epochs,
        train_losses=train_losses,
        val_losses=val_losses,
        val_accuracies=val_accuracies,
        val_metrics=final_val_metrics,
        test_metrics=final_test_metrics,
        duration_seconds=round(duration, 2),
        device_used=str(device),
        logs=logs,
    )
