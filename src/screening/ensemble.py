"""
Ensemble disagreement analysis utilities.

Computes pairwise and multi-model disagreement metrics to identify
samples where different models consistently disagree — a strong
indicator of label noise.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def compute_pairwise_disagreement(
    model_probs: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Compute pairwise disagreement rates between models.

    Disagreement rate = fraction of samples where two models predict
    different classes.

    Args:
        model_probs: {model_name: probability_array_of_shape_(N, C)}

    Returns:
        DataFrame with pairwise disagreement rates.
    """
    model_names = list(model_probs.keys())
    n_models = len(model_names)

    # Get hard predictions
    predictions = {
        name: probs.argmax(axis=1)
        for name, probs in model_probs.items()
    }

    results = []
    for i in range(n_models):
        for j in range(i + 1, n_models):
            a, b = model_names[i], model_names[j]
            disagree_rate = (predictions[a] != predictions[b]).mean()
            results.append({
                "model_a": a,
                "model_b": b,
                "disagreement_rate": disagree_rate,
            })

    return pd.DataFrame(results)


def compute_kl_divergence_matrix(
    model_probs: Dict[str, np.ndarray],
    epsilon: float = 1e-8,
) -> np.ndarray:
    """
    Compute average KL divergence between each pair of model output distributions.

    Args:
        model_probs: {model_name: (N, C) probability arrays}
        epsilon: Small value for numerical stability.

    Returns:
        Matrix of shape (M, M) where M = number of models.
    """
    names = list(model_probs.keys())
    M = len(names)
    kl_matrix = np.zeros((M, M))

    for i in range(M):
        for j in range(M):
            if i == j:
                continue
            p = model_probs[names[i]] + epsilon
            q = model_probs[names[j]] + epsilon
            kl = (p * np.log(p / q)).sum(axis=1).mean()
            kl_matrix[i, j] = kl

    return kl_matrix


def identify_hard_disagreement_samples(
    predictions: np.ndarray,
    threshold: float = 0.75,
) -> np.ndarray:
    """
    Identify samples where the ensemble is split (no clear majority).

    Args:
        predictions: (num_models, N) array of predicted class indices.
        threshold: Majority fraction threshold (e.g., 0.75 means at least
                   75% of models must agree).

    Returns:
        Boolean array of length N; True for hard-disagreement samples.
    """
    num_models, num_samples = predictions.shape

    # For each sample, find the most common prediction and its fraction
    hard_disagreement = np.zeros(num_samples, dtype=bool)

    for i in range(num_samples):
        unique, counts = np.unique(predictions[:, i], return_counts=True)
        majority_fraction = counts.max() / num_models
        hard_disagreement[i] = majority_fraction < threshold

    return hard_disagreement


def summarize_ensemble_agreement(
    scores_df: pd.DataFrame,
    model_names: List[str],
) -> dict:
    """
    Produce a summary of ensemble agreement statistics.

    Args:
        scores_df: DataFrame from compute_ensemble_scores.
        model_names: List of model names in the ensemble.

    Returns:
        Dictionary of summary statistics.
    """
    conf_cols = [f"conf_{name}" for name in model_names]

    summary = {
        "num_samples": len(scores_df),
        "num_flagged": int(scores_df["is_flagged"].sum()),
        "flag_rate": float(scores_df["is_flagged"].mean()),
        "mean_max_confidence": float(scores_df["mean_max_confidence"].mean()),
        "mean_disagreement": float(scores_df["ensemble_disagreement"].mean()),
        "mean_entropy": float(scores_df["entropy"].mean()),
        "ensemble_majority_accuracy": float(scores_df["prediction_correct"].mean()),
        "per_model_mean_conf": {
            name: float(scores_df[f"conf_{name}"].mean())
            for name in model_names
        },
    }

    return summary
