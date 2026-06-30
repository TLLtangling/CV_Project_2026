"""
Stage 2: Similarity Analysis
=============================
Detects visually near-identical images between the ImageNet training and
validation sets that have conflicting labels. This catches:
  1. Images that appear in both train and val with different labels
  2. Near-duplicate images with different class assignments

Uses FAISS for efficient approximate nearest neighbor search.
"""

import os
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.similarity.feature_extraction import (
    create_feature_extractor,
    extract_features_with_labels,
    load_features,
    save_features,
)


# ---------------------------------------------------------------------------
# FAISS-based similarity search
# ---------------------------------------------------------------------------

def build_faiss_index(
    features: np.ndarray,
    index_type: str = "IVFPQ",
    nlist: int = 4096,
    m: int = 64,        # PQ sub-quantizers
    nbits: int = 8,     # bits per sub-quantizer
) -> "faiss.Index":
    """
    Build a FAISS index for efficient nearest neighbor search.

    Args:
        features: (N, D) array of float32 features.
        index_type: "Flat" (exact), "IVF" (approximate), "IVFPQ" (compressed).
        nlist: Number of Voronoi cells for IVF.
        m: Number of sub-quantizers for PQ.
        nbits: Bits per sub-quantizer.

    Returns:
        FAISS index with features added.
    """
    import faiss

    d = features.shape[1]
    features = features.astype(np.float32)

    if index_type == "Flat":
        index = faiss.IndexFlatIP(d)  # Inner product (cosine for normalized vecs)
    elif index_type == "IVF":
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        # Train the index
        index.train(features)
    elif index_type == "IVFPQ":
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits)
        index.train(features)
    else:
        raise ValueError(f"Unknown index type: {index_type}")

    index.add(features)
    return index


def find_nearest_neighbors(
    index: "faiss.Index",
    query_features: np.ndarray,
    k: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Search for k-nearest neighbors using FAISS.

    Args:
        index: FAISS index containing the database features.
        query_features: (M, D) query features.
        k: Number of neighbors to retrieve.

    Returns:
        (distances_Mxk, indices_Mxk)
    """
    query_features = query_features.astype(np.float32)
    distances, indices = index.search(query_features, k)
    return distances, indices


# ---------------------------------------------------------------------------
# Conflicting-label detection
# ---------------------------------------------------------------------------

@dataclass
class ConflictingPair:
    """A pair of train/val images that are visually similar but have different labels."""
    train_idx: int
    val_idx: int
    train_label: int
    val_label: int
    cosine_similarity: float
    train_path: str = ""
    val_path: str = ""


def detect_label_conflicts(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    train_indices: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    val_indices: np.ndarray,
    similarity_threshold: float = 0.92,
    top_k_nn: int = 5,
    index_type: str = "IVFPQ",
) -> List[ConflictingPair]:
    """
    Detect training images that are near-duplicates of validation images
    but have different labels.

    Strategy:
      1. Build FAISS index on training features.
      2. For each validation image, find k-nearest training neighbors.
      3. Flag pairs where cosine similarity > threshold AND labels differ.

    Args:
        train_features: (N_train, D)
        train_labels: (N_train,)
        train_indices: (N_train,) — original dataset indices.
        val_features: (N_val, D)
        val_labels: (N_val,)
        val_indices: (N_val,)
        similarity_threshold: Cosine similarity threshold for near-duplicate.
        top_k_nn: K for KNN search.
        index_type: FAISS index type.

    Returns:
        List of ConflictingPair objects.
    """
    print(f"\n  Building FAISS index ({index_type}) on {len(train_features):,} training features ...")
    index = build_faiss_index(train_features, index_type=index_type)

    print(f"  Searching {len(val_features):,} validation images (K={top_k_nn}) ...")
    distances, nn_indices = find_nearest_neighbors(
        index, val_features.astype(np.float32), k=top_k_nn
    )

    # Distance is inner product; for normalized vectors, this IS cosine similarity
    conflicts: List[ConflictingPair] = []

    # Use set to avoid duplicate train indices being flagged multiple times
    seen_train_indices: set = set()

    print("  Scanning for label conflicts ...")
    for val_pos in tqdm(range(len(val_features)), desc="  Checking conflicts", unit="img"):
        val_label = val_labels[val_pos]
        val_idx = val_indices[val_pos]

        for nn_pos in range(top_k_nn):
            sim = float(distances[val_pos, nn_pos])
            train_pos_in_db = nn_indices[val_pos, nn_pos]

            if train_pos_in_db < 0 or train_pos_in_db >= len(train_labels):
                continue

            train_label = train_labels[train_pos_in_db]
            train_idx = train_indices[train_pos_in_db]

            # Conflict: high similarity + different labels
            if sim >= similarity_threshold and train_label != val_label:
                if train_idx not in seen_train_indices:
                    seen_train_indices.add(train_idx)
                    conflicts.append(ConflictingPair(
                        train_idx=int(train_idx),
                        val_idx=int(val_idx),
                        train_label=int(train_label),
                        val_label=int(val_label),
                        cosine_similarity=sim,
                    ))

    # Sort by similarity descending (most convincing duplicates first)
    conflicts.sort(key=lambda x: x.cosine_similarity, reverse=True)

    print(f"  Found {len(conflicts):,} train-val conflicting pairs "
          f"(sim ≥ {similarity_threshold}, labels differ)")

    return conflicts


def conflicts_to_dataframe(conflicts: List[ConflictingPair]) -> pd.DataFrame:
    """Convert list of ConflictingPair to a DataFrame."""
    if not conflicts:
        return pd.DataFrame(columns=[
            "train_idx", "val_idx", "train_label", "val_label",
            "cosine_similarity", "train_path", "val_path",
        ])

    return pd.DataFrame([
        {
            "train_idx": c.train_idx,
            "val_idx": c.val_idx,
            "train_label": c.train_label,
            "val_label": c.val_label,
            "cosine_similarity": c.cosine_similarity,
            "train_path": c.train_path,
            "val_path": c.val_path,
        }
        for c in conflicts
    ])


# ---------------------------------------------------------------------------
# Self-similarity within training set
# ---------------------------------------------------------------------------

def detect_intra_class_outliers(
    features: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    outlier_frac: float = 0.05,
) -> np.ndarray:
    """
    Detect samples that are visually dissimilar from others in the same class.
    These may be mislabeled (the image doesn't look like its label-mates).

    For each class, compute the mean centroid and flag the samples furthest
    from the centroid.

    Args:
        features: (N, D) normalized feature vectors.
        labels: (N,) class labels.
        indices: (N,) original indices.
        outlier_frac: Fraction of each class to flag as outliers.

    Returns:
        Boolean array of length N indicating outlier samples.
    """
    unique_labels = np.unique(labels)
    is_outlier = np.zeros(len(features), dtype=bool)

    for label in tqdm(unique_labels, desc="  Intra-class analysis", unit="class"):
        mask = labels == label
        class_features = features[mask]

        if len(class_features) < 10:
            continue

        # Centroid of the class
        centroid = class_features.mean(axis=0, keepdims=True)
        # Cosine similarity to centroid
        sims = (class_features * centroid).sum(axis=1)

        # Flag the lowest-similarity samples
        n_outliers = max(1, int(len(class_features) * outlier_frac))
        outlier_threshold = np.partition(sims, n_outliers)[n_outliers]

        class_global_indices = np.where(mask)[0]
        outlier_local = sims <= outlier_threshold
        is_outlier[class_global_indices[outlier_local]] = True

    return is_outlier


# ---------------------------------------------------------------------------
# Full similarity analysis pipeline
# ---------------------------------------------------------------------------

def run_similarity_analysis(
    train_loader,
    val_loader,
    feature_extractor_name: str = "convnext_base",
    similarity_threshold: float = 0.92,
    top_k_nn: int = 5,
    index_type: str = "IVFPQ",
    device: str = "cuda",
    cache_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the complete similarity analysis stage.

    Args:
        train_loader: DataLoader for training set.
        val_loader: DataLoader for validation set.
        feature_extractor_name: Model to use for feature extraction.
        similarity_threshold: Cosine similarity threshold.
        top_k_nn: K nearest neighbors to retrieve.
        index_type: FAISS index type.
        device: Compute device.
        cache_dir: Cache directory for features.

    Returns:
        (conflicts_df, intra_class_outliers_df)
    """
    print(f"\n{'='*60}")
    print("Stage 2: Similarity Analysis")
    print(f"{'='*60}")
    print(f"  Feature extractor: {feature_extractor_name}")
    print(f"  Similarity threshold: {similarity_threshold}")
    print(f"  K-NN: {top_k_nn}")
    print(f"  FAISS index: {index_type}")

    # ---- Load or extract features ----
    train_feat = load_features(cache_dir, "train", feature_extractor_name) if cache_dir else None
    val_feat = load_features(cache_dir, "val", feature_extractor_name) if cache_dir else None

    if train_feat is None or val_feat is None:
        print("\n  Loading feature extractor ...")
        extractor, feat_dim = create_feature_extractor(feature_extractor_name, device)

        if train_feat is None:
            print(f"  Extracting training features ({feature_extractor_name}) ...")
            train_features, train_labels, train_indices = extract_features_with_labels(
                extractor, train_loader, device, desc="  Train features"
            )
            if cache_dir:
                save_features(train_features, train_labels, train_indices,
                              cache_dir, "train", feature_extractor_name)
        else:
            train_features, train_labels, train_indices = train_feat

        if val_feat is None:
            print(f"  Extracting validation features ({feature_extractor_name}) ...")
            val_features, val_labels, val_indices = extract_features_with_labels(
                extractor, val_loader, device, desc="  Val features"
            )
            if cache_dir:
                save_features(val_features, val_labels, val_indices,
                              cache_dir, "val", feature_extractor_name)
        else:
            val_features, val_labels, val_indices = val_feat

        del extractor
        torch.cuda.empty_cache()
    else:
        train_features, train_labels, train_indices = train_feat
        val_features, val_labels, val_indices = val_feat
        print("  Loaded cached features.")

    print(f"  Train features: {train_features.shape}")
    print(f"  Val features:   {val_features.shape}")

    # ---- Cross-set conflict detection ----
    print("\n  [2a] Cross-set (train ↔ val) conflict detection ...")
    conflicts = detect_label_conflicts(
        train_features, train_labels, train_indices,
        val_features, val_labels, val_indices,
        similarity_threshold=similarity_threshold,
        top_k_nn=top_k_nn,
        index_type=index_type,
    )
    conflicts_df = conflicts_to_dataframe(conflicts)

    # ---- Intra-class outlier detection ----
    print("\n  [2b] Intra-class outlier detection ...")
    is_outlier = detect_intra_class_outliers(
        train_features, train_labels, train_indices,
        outlier_frac=0.05,
    )
    outlier_indices = train_indices[is_outlier]
    outlier_df = pd.DataFrame({
        "train_idx": outlier_indices,
        "train_label": train_labels[is_outlier],
        "reason": "intra_class_outlier",
    })

    print(f"\n  Cross-set conflicts found: {len(conflicts_df):,}")
    print(f"  Intra-class outliers found: {len(outlier_df):,}")

    return conflicts_df, outlier_df
