"""Inference engine: class probabilities, penultimate embeddings, MC Dropout, and Grad-CAM heatmaps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from ml_engine.models.architectures import MedicalClassifier, load_checkpoint, resolve_device
from ml_engine.training.trainer import MedicalImageDataset


@dataclass
class InferenceOutput:
    image_ids: list[int]
    probs: np.ndarray
    embeddings: np.ndarray
    mc_probs: np.ndarray | None = None


def predict_batch(
    checkpoint_path: str | Path,
    image_paths: list[str],
    image_ids: list[int],
    batch_size: int = 32,
    mc_passes: int = 0,
    device_pref: str = "auto",
) -> InferenceOutput:
    """Run batched inference producing probabilities, penultimate embeddings, and optional MC Dropout passes."""
    if not image_paths:
        return InferenceOutput(
            image_ids=[],
            probs=np.empty((0, 2), dtype=np.float64),
            embeddings=np.empty((0, 1), dtype=np.float32),
            mc_probs=None,
        )

    device = resolve_device(device_pref)
    model, ckpt = load_checkpoint(checkpoint_path, device=device)
    image_size = int(ckpt.get("image_size", 128))

    dummy_samples = [(p, 0) for p in image_paths]
    ds = MedicalImageDataset(dummy_samples, image_size=image_size, augment=False)
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=False, num_workers=0)

    all_probs = []
    all_embs = []
    model.eval()
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            logits, feats = model(xb, return_features=True)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_embs.append(feats.cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    embs_arr = np.concatenate(all_embs, axis=0)

    mc_arr = None
    if mc_passes >= 2:
        # Activate Dropout layers only, keeping BatchNorm in eval mode
        model.eval()
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.train()
        passes = []
        with torch.no_grad():
            for _ in range(mc_passes):
                pass_probs = []
                for xb, _ in loader:
                    xb = xb.to(device)
                    logits = model(xb)
                    pass_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
                passes.append(np.concatenate(pass_probs, axis=0))
        mc_arr = np.stack(passes, axis=0)

    return InferenceOutput(
        image_ids=list(image_ids),
        probs=probs_arr,
        embeddings=embs_arr,
        mc_probs=mc_arr,
    )


def predict_committee(
    committee_paths: list[str],
    image_paths: list[str],
    image_ids: list[int],
    batch_size: int = 32,
    device_pref: str = "auto",
) -> np.ndarray | None:
    """Run inference across all committee models returning shape (M, N, C)."""
    valid_paths = [p for p in committee_paths if Path(p).exists()]
    if len(valid_paths) < 2 or not image_paths:
        return None
    member_probs = []
    for path in valid_paths:
        out = predict_batch(
            path, image_paths=image_paths, image_ids=image_ids, batch_size=batch_size, device_pref=device_pref
        )
        member_probs.append(out.probs)
    return np.stack(member_probs, axis=0)


def generate_gradient_uncertainty_heatmap(
    checkpoint_path: str | Path,
    image_path: str | Path,
    output_heatmap_path: str | Path,
    device_pref: str = "auto",
) -> np.ndarray:
    """
    Generate Grad-CAM / gradient-weighted region salience map (IEEE.pdf Section V)
    for region-level inspection & explainable doctor review.
    Returns normalized 2D heatmap in [0, 1] and writes a blended PNG overlay.
    """
    device = resolve_device(device_pref)
    model, ckpt = load_checkpoint(checkpoint_path, device=device)
    image_size = int(ckpt.get("image_size", 128))
    model.eval()

    tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    with Image.open(image_path) as orig:
        rgb = orig.convert("RGB")
        inp = tf(rgb).unsqueeze(0).to(device)
        orig_np = np.asarray(rgb.resize((image_size, image_size), Image.Resampling.BILINEAR))

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_m, _i, out):
        activations.append(out.detach())

    def bwd_hook(_m, _gi, go):
        gradients.append(go[0].detach())

    h1 = model.target_conv_layer.register_forward_hook(fwd_hook)
    h2 = model.target_conv_layer.register_full_backward_hook(bwd_hook)
    try:
        inp.requires_grad_(True)
        logits = model(inp)
        pred_cls = int(torch.argmax(logits, dim=1).item())
        score = logits[0, pred_cls]
        model.zero_grad()
        score.backward()
    finally:
        h1.remove()
        h2.remove()

    if not activations or not gradients:
        cam = np.zeros((image_size, image_size), dtype=np.float32)
    else:
        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]   # (C, H, W)
        weights = torch.mean(grad, dim=(1, 2), keepdim=True)
        cam_t = torch.relu(torch.sum(weights * act, dim=0))
        cam_np = cam_t.cpu().numpy()
        cam_np = cv2.resize(cam_np, (image_size, image_size))
        mx = float(np.max(cam_np))
        cam = (cam_np / mx) if mx > 1e-8 else np.zeros((image_size, image_size), dtype=np.float32)

    heatmap_u8 = (np.clip(cam, 0.0, 1.0) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = (0.62 * orig_np + 0.38 * colored_rgb).astype(np.uint8)

    Path(output_heatmap_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(output_heatmap_path, format="PNG")
    return cam
