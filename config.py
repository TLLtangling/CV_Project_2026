"""
Global configuration for the Label-Noise Detection project.
All paths, model choices, and hyperparameters are centralized here.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


# Project root directory (where config.py lives)
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass
class PathConfig:
    """File-system paths.  All paths are relative to the project root."""
    # ImageNet paths (user may override via environment variables)
    imagenet_train: str = os.environ.get(
        "IMAGENET_TRAIN",
        os.path.join(os.environ.get("AUTODL_TMP", "/root/autodl-tmp"), "imagenet", "train")
    )
    imagenet_val: str = os.environ.get(
        "IMAGENET_VAL",
        os.path.join(os.environ.get("AUTODL_TMP", "/root/autodl-tmp"), "imagenet", "val")
    )
    # Output directory for cached features, results, logs
    output_dir: str = os.path.join(_PROJECT_ROOT, "outputs")
    cache_dir: str = os.path.join(output_dir, "cache")
    result_dir: str = os.path.join(output_dir, "results")
    log_dir: str = os.path.join(output_dir, "logs")


@dataclass
class ScreeningConfig:
    """Parameters for the model-based screening stage."""
    # Models used for inference
    models: List[str] = field(default_factory=lambda: [
        "resnet50",           # torchvision
        "vit_b_16",           # torchvision
        "convnext_base",      # torchvision
        "efficientnet_v2_s",  # torchvision
    ])
    # Batch size for inference
    batch_size: int = 128
    # Number of workers for data loading
    num_workers: int = 8
    # Confidence threshold: samples with max confidence below this are flagged
    confidence_threshold: float = 0.65
    # Ensemble disagreement threshold: if std of predictions > this, flag
    ensemble_disagreement_threshold: float = 0.25
    # Top-K most uncertain samples to retain from this stage
    top_k_uncertain: int = 50000
    # Device
    device: str = "cuda"


@dataclass
class SimilarityConfig:
    """Parameters for the similarity analysis stage."""
    # Feature extractor model
    feature_extractor: str = "convnext_base"
    # Layer to extract features from (None = penultimate)
    feature_layer: Optional[str] = None
    # Batch size for feature extraction
    batch_size: int = 128
    num_workers: int = 8
    # FAISS index type
    index_type: str = "Flat"  # Exact search, faster for <2M vectors (IVFPQ can stall on CPU)
    # Number of nearest neighbors to retrieve per validation image
    top_k_nn: int = 5
    # Cosine similarity threshold for near-duplicate detection
    similarity_threshold: float = 0.92
    # Device
    device: str = "cuda"


@dataclass
class VLMConfig:
    """Parameters for VLM-based verification."""
    # VLM model name (OpenAI CLIP, BLIP-2, etc.)
    model_name: str = "ViT-B-32"
    pretrained: str = "/root/.cache/open_clip/open_clip_pytorch_model.bin"  # OpenCLIP pretrained (local file)
    # Or use a local model path
    local_model_path: Optional[str] = None
    # Batch size
    batch_size: int = 64
    # Number of top VLM predictions to consider
    top_k_predictions: int = 5
    # Confidence gap: if VLM top-1 confidence is higher than original by this margin, flag
    confidence_gap_threshold: float = 0.3
    # Device
    device: str = "cuda"


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""
    paths: PathConfig = field(default_factory=PathConfig)
    screening: ScreeningConfig = field(default_factory=ScreeningConfig)
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    # Stages to run
    run_screening: bool = True
    run_similarity: bool = True
    run_vlm_verification: bool = True
    # Random seed
    seed: int = 42
    # Logging level
    log_level: str = "INFO"

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to a flat dictionary for logging."""
        result = {}
        for section in ["paths", "screening", "similarity", "vlm"]:
            for k, v in self.__dict__[section].__dict__.items():
                result[f"{section}.{k}"] = str(v)
        for k, v in self.__dict__.items():
            if k not in ("paths", "screening", "similarity", "vlm"):
                result[k] = str(v)
        return result


# Singleton default config
_config: Optional[PipelineConfig] = None


def get_config() -> PipelineConfig:
    """Get the global pipeline configuration (lazy init)."""
    global _config
    if _config is None:
        _config = PipelineConfig()
        os.makedirs(_config.paths.output_dir, exist_ok=True)
        os.makedirs(_config.paths.cache_dir, exist_ok=True)
        os.makedirs(_config.paths.result_dir, exist_ok=True)
        os.makedirs(_config.paths.log_dir, exist_ok=True)
    return _config
