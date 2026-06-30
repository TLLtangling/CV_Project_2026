#!/usr/bin/env python
"""
Convenience script: Run only the Similarity Analysis stage (Stage 2).
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config
from src.data.dataset import create_inference_dataloader
from src.similarity.analysis import run_similarity_analysis


def main():
    parser = argparse.ArgumentParser(description="Run Stage 2: Similarity Analysis")
    parser.add_argument("--train", type=str, required=True, help="Path to ImageNet train dir")
    parser.add_argument("--val", type=str, required=True, help="Path to ImageNet val dir")
    parser.add_argument("--output", type=str, default="./outputs", help="Output directory")
    parser.add_argument("--extractor", type=str, default="convnext_base")
    parser.add_argument("--sim-threshold", type=float, default=0.92)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    config = get_config()
    config.paths.imagenet_train = args.train
    config.paths.imagenet_val = args.val
    config.paths.output_dir = args.output
    config.similarity.feature_extractor = args.extractor
    config.similarity.similarity_threshold = args.sim_threshold
    config.similarity.batch_size = args.batch_size
    config.similarity.device = args.device

    train_loader, _ = create_inference_dataloader(
        args.train, batch_size=args.batch_size, track_paths=False,
    )
    val_loader, _ = create_inference_dataloader(
        args.val, batch_size=args.batch_size, track_paths=False,
    )

    conflicts_df, outlier_df = run_similarity_analysis(
        train_loader, val_loader,
        feature_extractor_name=args.extractor,
        similarity_threshold=args.sim_threshold,
        device=args.device,
        cache_dir=os.path.join(args.output, "cache"),
    )

    conflicts_df.to_csv(os.path.join(args.output, "stage2_conflicts.csv"), index=False)
    outlier_df.to_csv(os.path.join(args.output, "stage2_outliers.csv"), index=False)
    print(f"\nConflicts: {len(conflicts_df)} | Outliers: {len(outlier_df)}")


if __name__ == "__main__":
    main()
