"""
Stage 1: Model-Based Screening
================================
Uses an ensemble of pre-trained classifiers to identify candidate noisy samples
based on:
  1. Low maximum confidence (model is uncertain about its prediction)
  2. High ensemble disagreement (models disagree on the predicted class)
"""

import os
import json
import pickle
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import pandas as pd

from src.data.dataset import ImageNetWithPaths, get_val_transform


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_torchvision_model(model_name: str, device: str) -> nn.Module:
    """Load a pre-trained model from torchvision."""
    from torchvision import models

    model_map = {
        "resnet50": lambda: models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1),
        "resnet101": lambda: models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1),
        "resnet152": lambda: models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1),
        "vit_b_16": lambda: models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1),
        "vit_b_32": lambda: models.vit_b_32(weights=models.ViT_B_32_Weights.IMAGENET1K_V1),
        "vit_l_16": lambda: models.vit_l_16(weights=models.ViT_L_16_Weights.IMAGENET1K_V1),
        "convnext_base": lambda: models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1),
        "convnext_tiny": lambda: models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
        "efficientnet_v2_s": lambda: models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1),
        "efficientnet_v2_m": lambda: models.efficientnet_v2_m(weights=models.EfficientNet_V2_M_Weights.IMAGENET1K_V1),
        "swin_v2_b": lambda: models.swin_v2_b(weights=models.Swin_V2_B_Weights.IMAGENET1K_V1),
        "maxvit_t": lambda: models.maxvit_t(weights=models.MaxVit_T_Weights.IMAGENET1K_V1),
        "densenet201": lambda: models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1),
        "inception_v3": lambda: models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, aux_logits=False),
        "regnet_y_32gf": lambda: models.regnet_y_32gf(weights=models.RegNet_Y_32GF_Weights.IMAGENET1K_V1),
    }

    if model_name not in model_map:
        raise ValueError(
            f"Unknown model: {model_name}. Available: {list(model_map.keys())}"
        )

    model = model_map[model_name]()
    model = model.to(device)
    model.eval()
    return model


def load_model_ensemble(
    model_names: List[str],
    device: str = "cuda",
) -> Dict[str, nn.Module]:
    """
    Load an ensemble of pre-trained models.

    Args:
        model_names: List of model identifiers (e.g., ["resnet50", "vit_b_16"])
        device: Device to load models on.

    Returns:
        Dictionary mapping model name → loaded model.
    """
    ensemble = {}
    for name in model_names:
        print(f"  Loading {name} ...")
        ensemble[name] = _load_torchvision_model(name, device)
    return ensemble


# ---------------------------------------------------------------------------
# Inference & scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_predictions(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    desc: str = "Inference",
) -> np.ndarray:
    """
    Compute softmax probabilities for all samples using a single model.

    Args:
        model: Pre-trained model.
        dataloader: DataLoader yielding (images, labels, [paths]).
        device: Device.
        desc: Progress bar description.

    Returns:
        Array of shape (N, num_classes) with softmax probabilities.
    """
    model.eval()
    all_probs = []

    for batch in tqdm(dataloader, desc=desc, unit="batch"):
        images = batch[0].to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_probs, axis=0)


@torch.no_grad()
def compute_ensemble_scores(
    ensemble: Dict[str, nn.Module],
    dataloader: DataLoader,
    device: str = "cuda",
) -> pd.DataFrame:
    """
    Run full ensemble inference and compute per-sample uncertainty scores.

    For each sample we compute:
      - max_confidence: Highest softmax probability across all classes
                        (averaged across ensemble members)
      - mean_confidence: Mean of max confidences across models
      - ensemble_disagreement: Std deviation of predicted class probabilities
                                across ensemble members
      - predicted_label: Majority-vote label from the ensemble
      - original_label: The label from the dataset
      - entropy: Average predictive entropy across ensemble

    Args:
        ensemble: Dict of model_name → model.
        dataloader: DataLoader.
        device: Device.

    Returns:
        DataFrame with one row per sample containing all scores.
    """
    model_names = list(ensemble.keys())
    num_samples = len(dataloader.dataset)
    num_classes = 1000

    # Store per-model predictions: shape (num_models, N, num_classes)
    all_model_probs = np.zeros((len(model_names), num_samples, num_classes), dtype=np.float32)

    for i, (name, model) in enumerate(ensemble.items()):
        print(f"\n  [{i+1}/{len(model_names)}] Running {name} ...")
        probs = compute_predictions(model, dataloader, device, desc=f"  {name}")
        all_model_probs[i] = probs

    # ---- Aggregate statistics ----
    # Mean probability vector across ensemble
    mean_probs = all_model_probs.mean(axis=0)  # (N, num_classes)

    # Per-sample max confidence (from mean probs)
    max_conf_values = mean_probs.max(axis=1)   # (N,)
    predicted_labels = mean_probs.argmax(axis=1)  # (N,)

    # Per-model max confidence, then mean across models
    per_model_max = all_model_probs.max(axis=2)  # (num_models, N)
    mean_max_confidence = per_model_max.mean(axis=0)  # (N,)

    # Ensemble disagreement: std of predicted probabilities for the winning class
    # For each sample, get the probability each model assigned to the majority class
    majority_class_probs = np.array([
        all_model_probs[:, j, predicted_labels[j]]
        for j in range(num_samples)
    ])  # (N, num_models)
    ensemble_std = majority_class_probs.std(axis=1)  # (N,)

    # Predictive entropy (from mean probs)
    eps = 1e-8
    entropy = -(mean_probs * np.log(mean_probs + eps)).sum(axis=1)  # (N,)

    # Original labels from dataset
    original_labels = np.array([dataloader.dataset.dataset.targets[i] for i in range(num_samples)])

    # Build DataFrame
    df = pd.DataFrame({
        "index": np.arange(num_samples),
        "original_label": original_labels,
        "predicted_label": predicted_labels,
        "max_confidence": max_conf_values,
        "mean_max_confidence": mean_max_confidence,
        "ensemble_disagreement": ensemble_std,
        "entropy": entropy,
        "prediction_correct": (predicted_labels == original_labels),
    })

    # Per-model max confidence columns
    for i, name in enumerate(model_names):
        df[f"conf_{name}"] = per_model_max[i]

    return df


# ---------------------------------------------------------------------------
# Flagging / filtering
# ---------------------------------------------------------------------------

def flag_noisy_candidates(
    scores_df: pd.DataFrame,
    confidence_threshold: float = 0.65,
    disagreement_threshold: float = 0.25,
    top_k: Optional[int] = None,
) -> pd.DataFrame:
    """
    Flag candidate noisy samples based on screening criteria.

    A sample is flagged if ANY of:
      1. mean_max_confidence < confidence_threshold  (model uncertain)
      2. ensemble_disagreement > disagreement_threshold  (models disagree)
      3. prediction_correct == False  (ensemble majority disagrees with label)

    Results are sorted by a combined "noise score" (higher = more likely noisy).

    Args:
        scores_df: DataFrame from compute_ensemble_scores.
        confidence_threshold: Min confidence to avoid flagging.
        disagreement_threshold: Max allowed ensemble std.
        top_k: If set, return only the top-K most suspicious samples.

    Returns:
        DataFrame of flagged samples with noise_score column.
    """
    df = scores_df.copy()

    # Normalize metrics to [0, 1] for combination
    conf_norm = 1.0 - df["mean_max_confidence"]  # low confidence → high score
    dis_norm = df["ensemble_disagreement"] / df["ensemble_disagreement"].max() if df["ensemble_disagreement"].max() > 0 else 0
    ent_norm = df["entropy"] / df["entropy"].max() if df["entropy"].max() > 0 else 0
    wrong_pred = (~df["prediction_correct"]).astype(float)

    # Combined noise score
    df["noise_score"] = (
        0.35 * conf_norm +
        0.25 * dis_norm +
        0.15 * ent_norm +
        0.25 * wrong_pred
    )

    # Flag criteria
    df["flag_low_conf"] = df["mean_max_confidence"] < confidence_threshold
    df["flag_disagreement"] = df["ensemble_disagreement"] > disagreement_threshold
    df["flag_wrong_pred"] = ~df["prediction_correct"]
    df["is_flagged"] = (
        df["flag_low_conf"] | df["flag_disagreement"] | df["flag_wrong_pred"]
    )

    # Sort by noise score descending
    df = df.sort_values("noise_score", ascending=False).reset_index(drop=True)

    if top_k is not None:
        df = df.head(top_k)

    return df


# ---------------------------------------------------------------------------
# Full screening pipeline
# ---------------------------------------------------------------------------

def run_screening(
    dataloader: DataLoader,
    model_names: List[str],
    confidence_threshold: float = 0.65,
    disagreement_threshold: float = 0.25,
    top_k: int = 50000,
    device: str = "cuda",
    cache_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    Run the complete model-based screening stage.

    Args:
        dataloader: DataLoader for the training set.
        model_names: List of model names for the ensemble.
        confidence_threshold: Samples with confidence below this are flagged.
        disagreement_threshold: Samples with ensemble std above this are flagged.
        top_k: Retain only top-K most suspicious.
        device: Compute device.
        cache_dir: If provided, cache ensemble scores to disk.

    Returns:
        DataFrame of flagged candidate noisy samples.
    """
    # Check cache
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "ensemble_scores.pkl")

    if cache_path and os.path.exists(cache_path):
        print(f"\n[Stage 1] Loading cached ensemble scores from {cache_path}")
        scores_df = pd.read_pickle(cache_path)
    else:
        print(f"\n{'='*60}")
        print("Stage 1: Model-Based Screening")
        print(f"{'='*60}")
        print(f"  Ensemble: {model_names}")
        print(f"  Confidence threshold: {confidence_threshold}")
        print(f"  Disagreement threshold: {disagreement_threshold}")
        print(f"  Top-K: {top_k}")

        # Load ensemble
        print("\n  Loading models ...")
        ensemble = load_model_ensemble(model_names, device)

        # Compute scores
        scores_df = compute_ensemble_scores(ensemble, dataloader, device)

        # Cache
        if cache_path:
            scores_df.to_pickle(cache_path)
            print(f"  Cached scores to {cache_path}")

        # Free GPU memory
        del ensemble
        torch.cuda.empty_cache()

    # Flag candidates
    flagged_df = flag_noisy_candidates(
        scores_df,
        confidence_threshold=confidence_threshold,
        disagreement_threshold=disagreement_threshold,
        top_k=top_k,
    )

    n_flagged = flagged_df["is_flagged"].sum()
    print(f"\n  Total samples analyzed: {len(scores_df):,}")
    print(f"  Flagged as suspicious:  {n_flagged:,} ({100*n_flagged/len(scores_df):.2f}%)")
    print(f"  Returning top-{len(flagged_df):,} candidates for further analysis")

    return flagged_df
