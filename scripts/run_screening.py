#!/usr/bin/env python
"""
Convenience script: Run only the Model-Based Screening stage (Stage 1).
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config
from src.data.dataset import create_inference_dataloader
from src.screening.model_based import run_screening


def main():
    parser = argparse.ArgumentParser(description="Run Stage 1: Model-Based Screening")
    parser.add_argument("--train", type=str, required=True, help="Path to ImageNet train dir")
    parser.add_argument("--output", type=str, default="./outputs", help="Output directory")
    parser.add_argument("--models", type=str, nargs="+",
                        default=["resnet50", "vit_b_16", "convnext_base"],
                        help="Ensemble models")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=50000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    config = get_config()
    config.paths.imagenet_train = args.train
    config.paths.output_dir = args.output
    config.screening.models = args.models
    config.screening.batch_size = args.batch_size
    config.screening.top_k_uncertain = args.top_k
    config.screening.device = args.device

    loader, dataset = create_inference_dataloader(
        args.train,
        batch_size=args.batch_size,
        track_paths=True,
    )

    results = run_screening(
        loader,
        model_names=args.models,
        confidence_threshold=config.screening.confidence_threshold,
        disagreement_threshold=config.screening.ensemble_disagreement_threshold,
        top_k=args.top_k,
        device=args.device,
        cache_dir=os.path.join(args.output, "cache"),
    )

    out_path = os.path.join(args.output, "stage1_screening.csv")
    results.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
