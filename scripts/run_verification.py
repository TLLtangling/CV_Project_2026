#!/usr/bin/env python
"""
Convenience script: Run only the VLM Verification stage (Stage 3).
Takes the output of Stage 1 or Stage 2 as input.
"""

import os
import sys
import argparse

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config
from src.verification.vlm import VLMVerifier, rank_by_vlm_disagreement, summarize_vlm_results
from src.verification.manual_review import generate_review_sheet, create_review_html


def main():
    parser = argparse.ArgumentParser(description="Run Stage 3: VLM Verification")
    parser.add_argument("--input", type=str, required=True,
                        help="CSV of flagged samples (must have 'image_path' and 'original_label' columns)")
    parser.add_argument("--output", type=str, default="./outputs", help="Output directory")
    parser.add_argument("--model", type=str, default="ViT-B-32")
    parser.add_argument("--pretrained", type=str, default="laion2b_s34b_b79k")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load flagged samples
    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} flagged samples from {args.input}")

    required_cols = ["image_path", "original_label"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Input CSV must have column: {col}")

    # Initialize VLM
    verifier = VLMVerifier(
        model_name=args.model,
        pretrained=args.pretrained,
        device=args.device,
    )

    # Verify
    print(f"Running VLM verification on {len(df)} samples ...")
    results = verifier.verify_batch_from_paths(
        image_paths=df["image_path"].tolist(),
        original_labels=df["original_label"].tolist(),
        top_k=5,
        batch_size=args.batch_size,
    )

    # Rank
    vlm_df = rank_by_vlm_disagreement(results)

    # Save
    out_path = os.path.join(config.paths.result_dir, "stage3_vlm_verification.csv")
    vlm_df.to_csv(out_path, index=False)
    print(f"VLM results saved to {out_path}")

    # Summary
    summary = summarize_vlm_results(vlm_df)
    print("\nVLM Verification Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # Generate review sheet
    review_csv = os.path.join(args.output, "review_sheet.csv")
    generate_review_sheet(vlm_df, review_csv, image_root="", max_samples=1000)

    review_html = os.path.join(args.output, "review_gallery.html")
    create_review_html(vlm_df, review_html, image_root="", max_samples=200)


if __name__ == "__main__":
    main()
