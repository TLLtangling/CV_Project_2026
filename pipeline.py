"""
Main Pipeline Orchestrator
===========================
Ties together all three stages of the label-noise detection pipeline:
  1. Model-Based Screening
  2. Similarity Analysis
  3. VLM Verification

Produces a ranked list of candidate label errors, a review sheet for
manual verification, and a final report with efficiency metrics.
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, Optional

import pandas as pd
import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config, PipelineConfig
from src.data.dataset import create_dataloaders, create_inference_dataloader
from src.data.download import validate_imagenet_structure, print_dataset_info
from src.screening.model_based import run_screening
from src.screening.ensemble import summarize_ensemble_agreement
from src.similarity.analysis import run_similarity_analysis
from src.verification.vlm import VLMVerifier, rank_by_vlm_disagreement, summarize_vlm_results
from src.verification.manual_review import generate_review_sheet, create_review_html
from src.utils.metrics import ResourceTracker, DetectionMetrics
from src.utils.logging_utils import setup_logging, log_system_info


def run_pipeline(config: Optional[PipelineConfig] = None):
    """
    Execute the full label-noise detection pipeline.

    Args:
        config: Pipeline configuration. If None, uses default config.
    """
    if config is None:
        config = get_config()

    # ---- Setup ----
    logger = setup_logging(
        config.paths.log_dir,
        log_level=config.log_level,
    )
    log_system_info(logger)
    logger.info("Starting Label-Noise Detection Pipeline")
    logger.info(f"Config: {json.dumps(config.to_dict(), indent=2)}")

    resources = ResourceTracker()
    resources.start()
    resources.gpu_type = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    metrics = DetectionMetrics()
    stage_results: Dict = {}

    # ---- Validate dataset ----
    logger.info("Validating ImageNet dataset structure ...")
    print_dataset_info(config.paths.imagenet_train, config.paths.imagenet_val)

    train_valid, train_msg = validate_imagenet_structure(config.paths.imagenet_train)
    val_valid, val_msg = validate_imagenet_structure(config.paths.imagenet_val)

    if not train_valid:
        logger.error(f"Training set invalid: {train_msg}")
        logger.error("Cannot proceed without valid ImageNet training set.")
        logger.error("Set IMAGENET_TRAIN environment variable or update config.py")
        return

    if not val_valid:
        logger.warning(f"Validation set invalid: {val_msg}")
        logger.warning("Similarity analysis (Stage 2) will be skipped.")

    # ---- Create DataLoaders ----
    logger.info("Creating DataLoaders ...")
    train_loader, val_loader, train_dataset, val_dataset = create_dataloaders(
        config.paths.imagenet_train,
        config.paths.imagenet_val,
        batch_size=config.screening.batch_size,
        num_workers=config.screening.num_workers,
        image_size=224,
    )
    metrics.total_samples_analyzed = len(train_dataset)
    logger.info(f"Training samples: {len(train_dataset):,}")
    logger.info(f"Validation samples: {len(val_dataset):,}")

    # ---- Stage 1: Model-Based Screening ----
    all_flagged_indices = set()
    screening_results = None

    if config.run_screening:
        stage_start = time.time()
        logger.info("=" * 60)
        logger.info("STAGE 1: Model-Based Screening")
        logger.info("=" * 60)

        try:
            screening_results = run_screening(
                train_loader,
                model_names=config.screening.models,
                confidence_threshold=config.screening.confidence_threshold,
                disagreement_threshold=config.screening.ensemble_disagreement_threshold,
                top_k=config.screening.top_k_uncertain,
                device=config.screening.device,
                cache_dir=config.paths.cache_dir,
            )

            # Save stage 1 results
            screening_path = os.path.join(config.paths.result_dir, "stage1_screening.csv")
            screening_results.to_csv(screening_path, index=False)
            logger.info(f"Stage 1 results saved to {screening_path}")

            # Track flagged indices
            all_flagged_indices.update(screening_results["index"].tolist())

            # Summary
            summary = summarize_ensemble_agreement(
                screening_results, config.screening.models
            )
            stage_results["screening"] = summary
            logger.info(f"Stage 1 Summary: {json.dumps(summary, indent=2)}")

            stage_elapsed = time.time() - stage_start
            resources.record_stage("screening", stage_elapsed, gpu_count=1)
            logger.info(f"Stage 1 completed in {stage_elapsed:.1f}s")

        except Exception as e:
            logger.error(f"Stage 1 failed: {e}", exc_info=True)
            stage_results["screening"] = {"error": str(e)}

    # ---- Stage 2: Similarity Analysis ----
    conflict_indices = set()
    outlier_indices = set()

    if config.run_similarity and val_valid:
        stage_start = time.time()
        logger.info("=" * 60)
        logger.info("STAGE 2: Similarity Analysis")
        logger.info("=" * 60)

        try:
            # Use a simpler dataloader for feature extraction
            train_feat_loader, _ = create_inference_dataloader(
                config.paths.imagenet_train,
                batch_size=config.similarity.batch_size,
                num_workers=config.similarity.num_workers,
                track_paths=False,
            )
            val_feat_loader, _ = create_inference_dataloader(
                config.paths.imagenet_val,
                batch_size=config.similarity.batch_size,
                num_workers=config.similarity.num_workers,
                track_paths=False,
            )

            conflicts_df, outlier_df = run_similarity_analysis(
                train_feat_loader,
                val_feat_loader,
                feature_extractor_name=config.similarity.feature_extractor,
                similarity_threshold=config.similarity.similarity_threshold,
                top_k_nn=config.similarity.top_k_nn,
                index_type=config.similarity.index_type,
                device=config.similarity.device,
                cache_dir=config.paths.cache_dir,
            )

            # Save results
            if len(conflicts_df) > 0:
                conflicts_df.to_csv(
                    os.path.join(config.paths.result_dir, "stage2_conflicts.csv"),
                    index=False,
                )
                conflict_indices.update(conflicts_df["train_idx"].tolist())

            if len(outlier_df) > 0:
                outlier_df.to_csv(
                    os.path.join(config.paths.result_dir, "stage2_outliers.csv"),
                    index=False,
                )
                outlier_indices.update(outlier_df["train_idx"].tolist())

            all_flagged_indices.update(conflict_indices)
            all_flagged_indices.update(outlier_indices)

            stage_results["similarity"] = {
                "cross_set_conflicts": len(conflicts_df),
                "intra_class_outliers": len(outlier_df),
            }
            logger.info(f"Stage 2 Summary: {json.dumps(stage_results['similarity'], indent=2)}")

            stage_elapsed = time.time() - stage_start
            resources.record_stage("similarity", stage_elapsed, gpu_count=1)
            logger.info(f"Stage 2 completed in {stage_elapsed:.1f}s")

        except Exception as e:
            logger.error(f"Stage 2 failed: {e}", exc_info=True)
            stage_results["similarity"] = {"error": str(e)}

    # ---- Merge flagged samples from all stages ----
    metrics.total_flagged = len(all_flagged_indices)
    logger.info(f"Total unique flagged samples: {metrics.total_flagged:,}")

    # Build a unified flagged DataFrame
    # Get image paths for flagged indices
    flagged_list = sorted(all_flagged_indices)
    flagged_image_paths = []
    flagged_labels = []

    for idx in flagged_list:
        if idx < len(train_dataset):
            path, label = train_dataset.dataset.samples[idx]
            flagged_image_paths.append(path)
            flagged_labels.append(label)

    unified_df = pd.DataFrame({
        "train_idx": flagged_list[:len(flagged_image_paths)],
        "image_path": flagged_image_paths,
        "original_label": flagged_labels,
    })

    # Merge with screening scores if available
    if screening_results is not None and len(screening_results) > 0:
        screening_subset = screening_results[
            screening_results["index"].isin(flagged_list)
        ][["index", "mean_max_confidence", "ensemble_disagreement", "entropy", "noise_score"]]
        unified_df = unified_df.merge(
            screening_subset.rename(columns={"index": "train_idx"}),
            on="train_idx", how="left",
        )

    # ---- Stage 3: VLM Verification ----
    if config.run_vlm_verification and len(unified_df) > 0:
        stage_start = time.time()
        logger.info("=" * 60)
        logger.info("STAGE 3: VLM Verification")
        logger.info("=" * 60)

        try:
            verifier = VLMVerifier(
                model_name=config.vlm.model_name,
                pretrained=config.vlm.pretrained,
                device=config.vlm.device,
                cache_dir=config.paths.cache_dir,
            )

            # Verify flagged samples
            logger.info(f"Verifying {len(unified_df):,} flagged samples with VLM ...")
            vlm_results = verifier.verify_batch_from_paths(
                image_paths=unified_df["image_path"].tolist(),
                original_labels=unified_df["original_label"].tolist(),
                top_k=config.vlm.top_k_predictions,
                batch_size=config.vlm.batch_size,
            )

            # Rank by VLM disagreement
            vlm_df = rank_by_vlm_disagreement(
                vlm_results,
                confidence_gap_threshold=config.vlm.confidence_gap_threshold,
            )

            # Merge back with original info
            if "image_path" in vlm_df.columns:
                vlm_df = vlm_df.merge(
                    unified_df[["train_idx", "image_path"]],
                    on="image_path", how="left",
                )

            # Save VLM results
            vlm_path = os.path.join(config.paths.result_dir, "stage3_vlm_verification.csv")
            vlm_df.to_csv(vlm_path, index=False)
            logger.info(f"VLM results saved to {vlm_path}")

            # Summary
            vlm_summary = summarize_vlm_results(vlm_df)
            stage_results["vlm_verification"] = vlm_summary
            logger.info(f"Stage 3 Summary: {json.dumps(vlm_summary, indent=2)}")

            metrics.total_flagged = len(vlm_df)

            stage_elapsed = time.time() - stage_start
            resources.record_stage("vlm_verification", stage_elapsed, gpu_count=1)
            logger.info(f"Stage 3 completed in {stage_elapsed:.1f}s")

            # ---- Generate review sheet ----
            logger.info("Generating review materials ...")
            review_csv = os.path.join(config.paths.result_dir, "review_sheet.csv")
            generate_review_sheet(
                vlm_df,
                review_csv,
                image_root=config.paths.imagenet_train,
                max_samples=1000,
            )

            review_html = os.path.join(config.paths.result_dir, "review_gallery.html")
            create_review_html(
                vlm_df,
                review_html,
                image_root=config.paths.imagenet_train,
                max_samples=200,
            )

        except Exception as e:
            logger.error(f"Stage 3 failed: {e}", exc_info=True)
            stage_results["vlm_verification"] = {"error": str(e)}

    # ---- Finalize ----
    resources.stop()

    # Estimate human hours (assume 10 seconds per reviewed sample)
    estimated_review_count = min(len(unified_df), 1000) if len(unified_df) > 0 else 0
    resources.add_human_hours(estimated_review_count * 10 / 3600.0)

    metrics.total_reviewed = estimated_review_count
    # Note: total_confirmed_errors is updated after manual review via load_review_results

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"Total wall-clock time: {resources.total_wall_time_hours:.2f} hours")
    logger.info(f"Total GPU hours: {resources.gpu_hours:.2f}")
    logger.info(f"Estimated human hours: {resources.human_hours:.2f}")
    logger.info(f"Flagged samples: {metrics.total_flagged:,}")
    logger.info(f"Results saved to: {config.paths.result_dir}")
    logger.info("=" * 60)

    return unified_df, stage_results, resources


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Efficient Label-Noise Detection in ImageNet-1K",
    )
    parser.add_argument(
        "--train", type=str, default=None,
        help="Path to ImageNet training set",
    )
    parser.add_argument(
        "--val", type=str, default=None,
        help="Path to ImageNet validation set",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory for results",
    )
    parser.add_argument(
        "--skip-screening", action="store_true",
        help="Skip Stage 1 (Model-Based Screening)",
    )
    parser.add_argument(
        "--skip-similarity", action="store_true",
        help="Skip Stage 2 (Similarity Analysis)",
    )
    parser.add_argument(
        "--skip-vlm", action="store_true",
        help="Skip Stage 3 (VLM Verification)",
    )
    parser.add_argument(
        "--models", type=str, nargs="+",
        default=None,
        help="Models for the screening ensemble",
    )
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="Top-K uncertain samples to retain from screening",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Compute device (cuda / cpu)",
    )

    args = parser.parse_args()

    # Build config from CLI
    config = get_config()

    if args.train:
        config.paths.imagenet_train = args.train
    if args.val:
        config.paths.imagenet_val = args.val
    if args.output:
        config.paths.output_dir = args.output
        config.paths.cache_dir = os.path.join(args.output, "cache")
        config.paths.result_dir = os.path.join(args.output, "results")
        config.paths.log_dir = os.path.join(args.output, "logs")

    if args.skip_screening:
        config.run_screening = False
    if args.skip_similarity:
        config.run_similarity = False
    if args.skip_vlm:
        config.run_vlm_verification = False
    if args.models:
        config.screening.models = args.models
    if args.top_k:
        config.screening.top_k_uncertain = args.top_k

    config.screening.device = args.device
    config.similarity.device = args.device
    config.vlm.device = args.device

    run_pipeline(config)


if __name__ == "__main__":
    main()
