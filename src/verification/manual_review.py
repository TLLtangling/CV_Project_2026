"""
Manual review utilities.
Provides tools for efficient human-in-the-loop verification of flagged samples.
Generates review sheets and processes reviewer feedback.
"""

import os
import json
import csv
from typing import List, Dict, Optional
from pathlib import Path

import pandas as pd
import numpy as np
from PIL import Image


def generate_review_sheet(
    flagged_samples: pd.DataFrame,
    output_path: str,
    image_root: str,
    max_samples: Optional[int] = None,
    columns: Optional[List[str]] = None,
):
    """
    Generate a CSV review sheet for manual verification of flagged samples.

    The sheet includes:
      - Image path (relative)
      - Original label name
      - Suggested label (from VLM)
      - Confidence scores
      - A blank 'human_decision' column for the reviewer to fill.

    Args:
        flagged_samples: DataFrame of flagged samples.
        output_path: Where to save the CSV.
        image_root: Root directory of images (for relative paths).
        max_samples: Limit the number of samples in the sheet.
        columns: Columns to include.
    """
    if max_samples is not None:
        flagged_samples = flagged_samples.head(max_samples)

    if columns is None:
        columns = [
            "train_idx", "image_path", "original_label_name",
            "vlm_top1_name", "vlm_top1_score", "original_score",
            "confidence_gap", "severity",
        ]

    # Filter to columns that exist
    available_cols = [c for c in columns if c in flagged_samples.columns]
    df = flagged_samples[available_cols].copy()

    # Make paths relative
    if "image_path" in df.columns:
        df["image_path"] = df["image_path"].apply(
            lambda p: os.path.relpath(p, image_root) if isinstance(p, str) else p
        )

    # Add empty human decision column
    df["human_decision"] = ""  # INCORRECT / CORRECT / UNCLEAR
    df["human_correct_label"] = ""  # If incorrect, what is the correct label?
    df["human_notes"] = ""

    # Save
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  Review sheet saved to {output_path} ({len(df)} samples)")


def load_review_results(review_csv_path: str) -> pd.DataFrame:
    """
    Load a completed review sheet.

    Expected columns: human_decision, human_correct_label, human_notes
    """
    df = pd.read_csv(review_csv_path)
    return df


def compute_review_statistics(review_df: pd.DataFrame) -> Dict:
    """
    Compute statistics from human review results.

    human_decision values:
      - CORRECT*2: 模型质疑正确且CLIP建议标签正确 (label IS wrong, strongest signal)
      - CORRECT:   模型质疑正确但建议标签错误 (label IS wrong, model found it but fix is off)
      - INCORRECT: 模型质疑错误，原标签正确 (false alarm)
      - UNCLEAR:   无法判断

    Args:
        review_df: DataFrame with 'human_decision' column.

    Returns:
        Dictionary of statistics.
    """
    total = len(review_df)

    if "human_decision" not in review_df.columns:
        return {"total_reviewed": total, "error": "No human_decision column found"}

    decisions = review_df["human_decision"].dropna().str.strip().str.upper()

    correct2  = int((decisions == "CORRECT*2").sum())
    correct   = int((decisions == "CORRECT").sum())
    incorrect = int((decisions == "INCORRECT").sum())
    unclear   = int((decisions == "UNCLEAR").sum())
    decided   = correct2 + correct + incorrect + unclear
    unreviewed = total - decided

    # Both CORRECT*2 and CORRECT mean the label IS wrong → confirmed errors
    confirmed_errors = correct2 + correct

    stats = {
        "total_reviewed": total,
        "decided": decided,
        "CORRECT*2 (质疑正确+标签正确)": correct2,
        "CORRECT (质疑正确+标签错误)": correct,
        "INCORRECT (质疑错误/原标签正确)": incorrect,
        "UNCLEAR (无法判断)": unclear,
        "unreviewed": unreviewed,
        "confirmed_label_errors": confirmed_errors,
        "false_alarms": incorrect,
    }

    if decided > 0:
        stats["precision"] = round(confirmed_errors / decided, 4)
    else:
        stats["precision"] = 0.0

    return stats


def export_final_errors(
    review_df: pd.DataFrame,
    output_path: str,
):
    """
    Export the final list of confirmed label errors.

    Filters to rows where human_decision is CORRECT*2 or CORRECT
    (both mean the original label IS wrong).
    """
    if "human_decision" not in review_df.columns:
        print("  No review data to export.")
        return

    decisions = review_df["human_decision"].str.strip().str.upper()
    errors_df = review_df[decisions.isin(["CORRECT*2", "CORRECT"])].copy()

    if len(errors_df) == 0:
        print("  No confirmed errors to export.")
        return

    # Select key columns
    key_cols = [
        "train_idx", "image_path", "original_label_name",
        "human_correct_label", "human_notes",
    ]
    available = [c for c in key_cols if c in errors_df.columns]
    export_df = errors_df[available]

    export_df.to_csv(output_path, index=False)
    print(f"  Exported {len(export_df)} confirmed errors to {output_path}")


def create_review_html(
    flagged_samples: pd.DataFrame,
    output_path: str,
    image_root: str,
    max_samples: int = 200,
):
    """
    Create an interactive HTML page for reviewing flagged samples.
    Displays images side-by-side with metadata for efficient review.

    Args:
        flagged_samples: DataFrame with image_path, original_label_name, etc.
        output_path: Where to save the HTML file.
        image_root: Root directory for resolving relative paths.
        max_samples: Maximum samples to include.
    """
    df = flagged_samples.head(max_samples)

    html_parts = [
        "<!DOCTYPE html>",
        "<html><head>",
        "<meta charset='UTF-8'>",
        "<title>Label Noise Review</title>",
        "<style>",
        "  body { font-family: Arial, sans-serif; margin: 20px; }",
        "  .sample { border: 1px solid #ddd; margin: 10px 0; padding: 15px; ",
        "            border-radius: 8px; display: flex; align-items: center; gap: 20px; }",
        "  .sample img { max-width: 224px; max-height: 224px; border-radius: 4px; }",
        "  .info { flex: 1; }",
        "  .info table { border-collapse: collapse; width: 100%; }",
        "  .info td { padding: 4px 8px; border-bottom: 1px solid #eee; }",
        "  .info .label { font-weight: bold; color: #333; }",
        "  .severity-HIGH { border-left: 5px solid #e74c3c; }",
        "  .severity-MEDIUM { border-left: 5px solid #f39c12; }",
        "  .severity-LOW { border-left: 5px solid #3498db; }",
        "  h1 { color: #2c3e50; }",
        "  .summary { background: #ecf0f1; padding: 15px; border-radius: 8px; margin-bottom: 20px; }",
        "</style>",
        "</head><body>",
        f"<h1>🔍 Label Noise Review — Top {len(df)} Candidates</h1>",
        "<div class='summary'>",
        f"<strong>Total samples:</strong> {len(df)}<br>",
        f"<strong>Severity breakdown:</strong> ",
    ]

    if "severity" in df.columns:
        severity_counts = df["severity"].value_counts().to_dict()
        html_parts.append(
            ", ".join(f"{k}: {v}" for k, v in severity_counts.items())
        )
    html_parts.append("</div>")

    for _, row in df.iterrows():
        severity = row.get("severity", "LOW")
        img_path = row.get("image_path", "")
        if img_path and not os.path.isabs(img_path):
            img_path = os.path.join(image_root, img_path)

        html_parts.append(f"<div class='sample severity-{severity}'>")

        # Image
        if img_path and os.path.exists(img_path):
            html_parts.append(
                f"<img src='file:///{img_path.replace(os.sep, '/')}' "
                f"alt='sample image' />"
            )
        else:
            html_parts.append("<div style='width:224px;height:224px;background:#eee;"
                              "display:flex;align-items:center;justify-content:center;'>"
                              "No Image</div>")

        # Info table
        html_parts.append("<div class='info'><table>")
        for col in ["train_idx", "original_label_name", "vlm_top1_name",
                     "confidence_gap", "severity"]:
            if col in row.index:
                val = row[col]
                if isinstance(val, float):
                    val = f"{val:.4f}"
                html_parts.append(
                    f"<tr><td class='label'>{col}</td><td>{val}</td></tr>"
                )
        html_parts.append("</table></div></div>")

    html_parts.append("</body></html>")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))

    print(f"  Review HTML saved to {output_path}")
