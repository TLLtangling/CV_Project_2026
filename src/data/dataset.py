"""
ImageNet dataset loading utilities.
Handles both the standard ImageNet-1K directory structure and
provides efficient data loading with torch DataLoader.
"""

import os
import json
from typing import Tuple, List, Optional, Dict
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from PIL import Image


# ---------------------------------------------------------------------------
# ImageNet class index → human-readable label mapping
# ---------------------------------------------------------------------------

def load_imagenet_class_names() -> Dict[int, str]:
    """
    Load ImageNet-1K class index → class name mapping.
    Uses the built-in torchvision mapping (1000 classes).
    Returns: {class_idx: "class_name"}
    """
    try:
        # torchvision provides imagenet class names
        from torchvision.datasets import ImageNet
        # Try to read from a local file first, then fall back
        import urllib.request
        url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
        # Use a cached version
        cache_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "outputs", "cache",
            "imagenet_classes.txt"
        )
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)

        if not os.path.exists(cache_path):
            # Try to download, but fall back gracefully
            try:
                urllib.request.urlretrieve(url, cache_path)
            except Exception:
                # Generate numeric class names as fallback
                return {i: f"class_{i}" for i in range(1000)}

        with open(cache_path, "r") as f:
            classes = [line.strip() for line in f.readlines()]
        return {i: name for i, name in enumerate(classes)}
    except Exception:
        return {i: f"class_{i}" for i in range(1000)}


# ---------------------------------------------------------------------------
# Dataset wrapper with image path tracking
# ---------------------------------------------------------------------------

class ImageNetWithPaths(Dataset):
    """
    Wrapper around torchvision ImageFolder that also returns the image file path.
    Essential for tracking which specific images are flagged as noisy.
    """

    def __init__(self, root: str, transform=None):
        self.dataset = datasets.ImageFolder(root, transform=transform)
        self.root = root

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        image, label = self.dataset[idx]
        path, _ = self.dataset.samples[idx]
        return image, label, path

    @property
    def classes(self):
        return self.dataset.classes

    @property
    def class_to_idx(self):
        return self.dataset.class_to_idx


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def get_train_transform(image_size: int = 224) -> transforms.Compose:
    """Standard ImageNet training augmentation."""
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_val_transform(image_size: int = 224) -> transforms.Compose:
    """Standard ImageNet validation preprocessing."""
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def create_dataloaders(
    train_root: str,
    val_root: str,
    batch_size: int = 128,
    num_workers: int = 8,
    image_size: int = 224,
) -> Tuple[DataLoader, DataLoader, ImageNetWithPaths, datasets.ImageFolder]:
    """
    Create train and validation DataLoaders.

    Returns:
        train_loader, val_loader, train_dataset, val_dataset
    """
    train_transform = get_train_transform(image_size)
    val_transform = get_val_transform(image_size)

    train_dataset = ImageNetWithPaths(train_root, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_root, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,  # Important: keep order for tracking
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader, train_dataset, val_dataset


def create_inference_dataloader(
    root: str,
    batch_size: int = 128,
    num_workers: int = 8,
    image_size: int = 224,
    track_paths: bool = True,
) -> Tuple[DataLoader, Dataset]:
    """Create a single DataLoader for inference with optional path tracking."""
    transform = get_val_transform(image_size)

    if track_paths:
        dataset = ImageNetWithPaths(root, transform=transform)
    else:
        dataset = datasets.ImageFolder(root, transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return loader, dataset
