"""
Stage 3: Vision-Language Model (VLM) Verification
==================================================
Uses CLIP / OpenCLIP to suggest correct labels for flagged images.
A VLM can provide zero-shot classification that is independent of the
ImageNet training labels — if CLIP predicts a different class with high
confidence, the original label is likely wrong.
"""

import os
import json
from typing import List, Dict, Tuple, Optional, Union

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.data.dataset import load_imagenet_class_names


# ---------------------------------------------------------------------------
# VLM wrapper
# ---------------------------------------------------------------------------

class VLMVerifier:
    """
    Wrapper around OpenCLIP for zero-shot label verification.

    Supports:
      - Standard zero-shot classification using ImageNet class names
      - Custom prompt engineering for better accuracy
      - Batch inference
    """

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "cuda",
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize the VLM verifier.

        Args:
            model_name: OpenCLIP model name.
            pretrained: Pre-trained weights identifier.
            device: Compute device.
            cache_dir: Cache directory for model weights.
        """
        self.device = device
        self.model_name = model_name
        self.pretrained = pretrained

        print(f"  Loading OpenCLIP model: {model_name} ({pretrained}) ...")
        import open_clip

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, cache_dir=cache_dir
        )
        self.model = self.model.to(device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

        # Load ImageNet class names
        self.class_names = load_imagenet_class_names()
        self.idx_to_name = self.class_names
        self.name_to_idx = {v: k for k, v in self.class_names.items()}

        # Build text embeddings for all 1000 ImageNet classes
        self._build_text_embeddings()

    def _build_text_embeddings(self):
        """Pre-compute text embeddings for all ImageNet classes."""
        print("  Building text embeddings for 1000 ImageNet classes ...")

        # Use multiple prompt templates for robustness
        templates = [
            "a photo of a {label}.",
            "a picture of a {label}.",
            "an image of a {label}.",
            "a {label} in the scene.",
            "a close-up of a {label}.",
        ]

        all_text_features = []

        for template in templates:
            class_texts = [
                template.format(label=name.replace("_", " "))
                for name in self.class_names.values()
            ]

            # Tokenize in batches
            text_features_list = []
            bs = 256
            for i in range(0, len(class_texts), bs):
                batch_texts = class_texts[i:i + bs]
                tokens = self.tokenizer(batch_texts).to(self.device)
                with torch.no_grad():
                    feats = self.model.encode_text(tokens)
                    feats = F.normalize(feats, dim=1)
                text_features_list.append(feats.cpu())

            template_features = torch.cat(text_features_list, dim=0)
            all_text_features.append(template_features)

        # Average across templates
        self.text_features = torch.stack(all_text_features, dim=0).mean(dim=0)
        self.text_features = F.normalize(self.text_features, dim=1)
        print(f"  Text embeddings shape: {self.text_features.shape}")

    @torch.no_grad()
    def verify_image(
        self,
        image: Union[Image.Image, torch.Tensor],
        original_label: int,
        top_k: int = 5,
    ) -> Dict:
        """
        Verify a single image using CLIP zero-shot classification.

        Args:
            image: PIL Image or preprocessed tensor.
            original_label: The ImageNet label index assigned in the dataset.
            top_k: Number of top predictions to return.

        Returns:
            Dictionary with:
              - top_k_indices: Top-K predicted class indices
              - top_k_scores: Corresponding cosine similarity scores
              - top_k_labels: Human-readable labels
              - original_label: The original label
              - original_score: CLIP score for the original label
              - is_suspicious: Whether CLIP strongly disagrees with original
              - suggested_label: CLIP's best guess
              - confidence_gap: CLIP top-1 score minus original label score
        """
        # Preprocess image if needed
        if isinstance(image, Image.Image):
            img_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        elif isinstance(image, torch.Tensor):
            img_tensor = image.unsqueeze(0).to(self.device)
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        # Encode image
        image_features = self.model.encode_image(img_tensor)
        image_features = F.normalize(image_features, dim=1)

        # Compute similarity with all class texts
        text_features = self.text_features.to(self.device)
        similarity = (image_features @ text_features.T).squeeze(0)  # (1000,)

        # Softmax over classes
        scores = F.softmax(similarity * 100.0, dim=0)  # Temperature scaling

        # Top-K
        top_k_scores, top_k_indices = torch.topk(scores, k=top_k)

        top_k_indices = top_k_indices.cpu().tolist()
        top_k_scores = top_k_scores.cpu().tolist()
        top_k_labels = [self.idx_to_name.get(i, f"class_{i}") for i in top_k_indices]

        original_score = scores[original_label].item()

        result = {
            "top_k_indices": top_k_indices,
            "top_k_scores": top_k_scores,
            "top_k_labels": top_k_labels,
            "original_label": original_label,
            "original_label_name": self.idx_to_name.get(original_label, f"class_{original_label}"),
            "original_score": original_score,
            "vlm_top1_label": top_k_indices[0],
            "vlm_top1_score": top_k_scores[0],
            "vlm_top1_name": top_k_labels[0],
            "confidence_gap": top_k_scores[0] - original_score,
            "is_suspicious": (top_k_indices[0] != original_label) and (top_k_scores[0] > original_score + 0.1),
        }

        return result

    @torch.no_grad()
    def verify_batch_from_paths(
        self,
        image_paths: List[str],
        original_labels: List[int],
        top_k: int = 5,
        batch_size: int = 64,
    ) -> List[Dict]:
        """
        Verify a batch of images from file paths.

        Args:
            image_paths: List of image file paths.
            original_labels: Corresponding original labels.
            top_k: Number of top predictions.
            batch_size: Processing batch size.

        Returns:
            List of verification result dictionaries.
        """
        results = []

        for i in tqdm(range(0, len(image_paths), batch_size), desc="  VLM verification", unit="batch"):
            batch_paths = image_paths[i:i + batch_size]
            batch_labels = original_labels[i:i + batch_size]

            # Load and preprocess images
            batch_tensors = []
            valid_paths = []
            valid_labels = []

            for path, label in zip(batch_paths, batch_labels):
                try:
                    img = Image.open(path).convert("RGB")
                    tensor = self.preprocess(img)
                    batch_tensors.append(tensor)
                    valid_paths.append(path)
                    valid_labels.append(label)
                except Exception as e:
                    results.append({
                        "image_path": path,
                        "original_label": label,
                        "error": str(e),
                        "is_suspicious": False,
                    })
                    continue

            if not batch_tensors:
                continue

            # Batch encode images
            img_tensors = torch.stack(batch_tensors).to(self.device)
            image_features = self.model.encode_image(img_tensors)
            image_features = F.normalize(image_features, dim=1)

            # Compute similarity
            text_features = self.text_features.to(self.device)
            similarity = image_features @ text_features.T  # (B, 1000)
            scores = F.softmax(similarity * 100.0, dim=1)

            # Process each image
            for j, (path, orig_label) in enumerate(zip(valid_paths, valid_labels)):
                sample_scores = scores[j]
                top_k_scores, top_k_indices = torch.topk(sample_scores, k=top_k)

                top_k_idx_list = top_k_indices.cpu().tolist()
                top_k_score_list = top_k_scores.cpu().tolist()
                top_k_label_list = [
                    self.idx_to_name.get(idx, f"class_{idx}")
                    for idx in top_k_idx_list
                ]

                orig_score = sample_scores[orig_label].item()
                vlm_top1 = top_k_idx_list[0]
                vlm_top1_score = top_k_score_list[0]
                gap = vlm_top1_score - orig_score

                results.append({
                    "image_path": path,
                    "original_label": orig_label,
                    "original_label_name": self.idx_to_name.get(orig_label, f"class_{orig_label}"),
                    "original_score": orig_score,
                    "vlm_top1_label": vlm_top1,
                    "vlm_top1_score": vlm_top1_score,
                    "vlm_top1_name": top_k_label_list[0],
                    "confidence_gap": gap,
                    "is_suspicious": (vlm_top1 != orig_label) and (gap > 0.1),
                    "top_k_indices": top_k_idx_list,
                    "top_k_scores": top_k_score_list,
                    "top_k_labels": top_k_label_list,
                })

        return results


# ---------------------------------------------------------------------------
# VLM-based re-ranking of flagged samples
# ---------------------------------------------------------------------------

def rank_by_vlm_disagreement(
    vlm_results: List[Dict],
    confidence_gap_threshold: float = 0.3,
) -> pd.DataFrame:
    """
    Rank flagged samples by how strongly the VLM disagrees with the
    original label.

    Args:
        vlm_results: List of verification results from VLMVerifier.
        confidence_gap_threshold: Minimum gap to consider as strong disagreement.

    Returns:
        DataFrame sorted by confidence_gap descending (most suspicious first).
    """
    df = pd.DataFrame(vlm_results)

    if "confidence_gap" not in df.columns:
        return df

    # Add severity level
    def classify_severity(gap: float) -> str:
        if gap > 0.5:
            return "HIGH"
        elif gap > 0.3:
            return "MEDIUM"
        elif gap > 0.1:
            return "LOW"
        else:
            return "NEGLIGIBLE"

    df["severity"] = df["confidence_gap"].apply(classify_severity)
    df["strong_disagreement"] = df["confidence_gap"] > confidence_gap_threshold

    # Sort by confidence gap (most suspicious first)
    df = df.sort_values("confidence_gap", ascending=False).reset_index(drop=True)

    return df


def summarize_vlm_results(df: pd.DataFrame) -> Dict:
    """Generate summary statistics for VLM verification results."""
    total = len(df)
    suspicious = df["is_suspicious"].sum() if "is_suspicious" in df.columns else 0
    strong = df["strong_disagreement"].sum() if "strong_disagreement" in df.columns else 0

    summary = {
        "total_verified": total,
        "suspicious_count": int(suspicious),
        "suspicious_rate": float(suspicious / total) if total > 0 else 0.0,
        "strong_disagreement_count": int(strong),
        "strong_disagreement_rate": float(strong / total) if total > 0 else 0.0,
        "mean_confidence_gap": float(df["confidence_gap"].mean()) if "confidence_gap" in df.columns else 0.0,
        "severity_distribution": df["severity"].value_counts().to_dict() if "severity" in df.columns else {},
    }

    return summary
