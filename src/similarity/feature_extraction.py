"""
Feature extraction for similarity analysis.
Extracts deep feature embeddings from pre-trained CNNs/ViTs for efficient
similarity computation.
"""

import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Feature extractor factory
# ---------------------------------------------------------------------------

def create_feature_extractor(
    model_name: str,
    device: str = "cuda",
) -> Tuple[nn.Module, int]:
    """
    Create a feature extractor by loading a pre-trained model and
    removing its classification head.

    Args:
        model_name: Model identifier (e.g., "convnext_base", "resnet50").
        device: Device.

    Returns:
        (feature_extractor_module, feature_dimension)
    """
    from torchvision import models

    # Maps model name → (builder, feature_dim, hook_or_replace)
    model_configs = {
        "resnet50": (models.resnet50, 2048, "avgpool"),
        "resnet101": (models.resnet101, 2048, "avgpool"),
        "resnet152": (models.resnet152, 2048, "avgpool"),
        "convnext_base": (models.convnext_base, 1024, "avgpool"),
        "convnext_tiny": (models.convnext_tiny, 768, "avgpool"),
        "vit_b_16": (models.vit_b_16, 768, "heads"),
        "vit_b_32": (models.vit_b_32, 768, "heads"),
        "efficientnet_v2_s": (models.efficientnet_v2_s, 1280, "avgpool"),
        "swin_v2_b": (models.swin_v2_b, 1024, "avgpool"),
        "densenet201": (models.densenet201, 1920, "classifier"),
    }

    if model_name not in model_configs:
        raise ValueError(
            f"Unknown feature extractor: {model_name}. "
            f"Available: {list(model_configs.keys())}"
        )

    builder, feat_dim, removal_key = model_configs[model_name]

    # Load model with pre-trained weights
    weights_map = {
        "resnet50": models.ResNet50_Weights.IMAGENET1K_V1,
        "resnet101": models.ResNet101_Weights.IMAGENET1K_V1,
        "resnet152": models.ResNet152_Weights.IMAGENET1K_V1,
        "convnext_base": models.ConvNeXt_Base_Weights.IMAGENET1K_V1,
        "convnext_tiny": models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
        "vit_b_16": models.ViT_B_16_Weights.IMAGENET1K_V1,
        "vit_b_32": models.ViT_B_32_Weights.IMAGENET1K_V1,
        "efficientnet_v2_s": models.EfficientNet_V2_S_Weights.IMAGENET1K_V1,
        "swin_v2_b": models.Swin_V2_B_Weights.IMAGENET1K_V1,
        "densenet201": models.DenseNet201_Weights.IMAGENET1K_V1,
    }

    model = builder(weights=weights_map.get(model_name))

    # Remove classifier head → turn into feature extractor
    if removal_key == "avgpool":
        # For ResNet-style: keep everything up to (but not including) fc
        if hasattr(model, "fc"):
            model.fc = nn.Identity()
        elif hasattr(model, "classifier") and isinstance(model.classifier, nn.Sequential):
            # ConvNeXt
            model.classifier[-1] = nn.Identity()
        else:
            # Generic: try to replace the last linear layer
            model.classifier = nn.Identity()
    elif removal_key == "heads":
        # ViT: replace heads with Identity
        if hasattr(model, "heads"):
            model.heads = nn.Identity()
        else:
            model.head = nn.Identity()
    elif removal_key == "classifier":
        # DenseNet
        model.classifier = nn.Identity()

    model = model.to(device)
    model.eval()

    return model, feat_dim


# ---------------------------------------------------------------------------
# Batch feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    desc: str = "Extracting features",
    normalize: bool = True,
) -> np.ndarray:
    """
    Extract feature embeddings for all samples in a DataLoader.

    Args:
        model: Feature extractor (without classification head).
        dataloader: DataLoader.
        device: Device.
        desc: Progress bar description.
        normalize: If True, L2-normalize features.

    Returns:
        Feature array of shape (N, D).
    """
    model.eval()
    all_features = []

    for batch in tqdm(dataloader, desc=desc, unit="batch"):
        images = batch[0].to(device)
        features = model(images)

        # Handle potential tuple outputs
        if isinstance(features, tuple):
            features = features[0]

        # Flatten if needed
        if features.dim() > 2:
            features = features.flatten(1)

        if normalize:
            features = nn.functional.normalize(features, p=2, dim=1)

        all_features.append(features.cpu().numpy())

    return np.concatenate(all_features, axis=0)


@torch.no_grad()
def extract_features_with_labels(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    desc: str = "Extracting features",
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract features, labels, and indices for all samples.

    Returns:
        (features_NxD, labels_N, indices_N)
    """
    model.eval()
    all_features = []
    all_labels = []
    all_indices = []

    offset = 0
    for batch in tqdm(dataloader, desc=desc, unit="batch"):
        images = batch[0].to(device)
        labels = batch[1].numpy()
        features = model(images)

        if isinstance(features, tuple):
            features = features[0]
        if features.dim() > 2:
            features = features.flatten(1)
        if normalize:
            features = nn.functional.normalize(features, p=2, dim=1)

        all_features.append(features.cpu().numpy())
        all_labels.append(labels)
        all_indices.append(np.arange(offset, offset + len(labels)))
        offset += len(labels)

    return (
        np.concatenate(all_features, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_indices, axis=0),
    )


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

def save_features(
    features: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    cache_dir: str,
    split: str,
    model_name: str,
):
    """Save extracted features to disk."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"features_{split}_{model_name}.npz")
    np.savez_compressed(path, features=features, labels=labels, indices=indices)
    print(f"  Saved {split} features to {path}")


def load_features(
    cache_dir: str,
    split: str,
    model_name: str,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load cached features if they exist."""
    path = os.path.join(cache_dir, f"features_{split}_{model_name}.npz")
    if os.path.exists(path):
        data = np.load(path)
        return data["features"], data["labels"], data["indices"]
    return None
