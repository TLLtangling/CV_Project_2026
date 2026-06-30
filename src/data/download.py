"""
Utilities for downloading/preparing ImageNet-1K dataset.
Supports automatic download via aria2c (multi-threaded, resumable)
from the official ImageNet server.
"""

import os
import subprocess
import sys
from typing import Optional, Tuple

# Official ImageNet-1K (ILSVRC 2012) download URLs
IMAGENET_TRAIN_URL = (
    "https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_train.tar"
)
IMAGENET_VAL_URL = (
    "https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar"
)


def validate_imagenet_structure(root: str) -> Tuple[bool, str]:
    """
    Validate that a directory follows the ImageNet-1K structure:
        root/
        ├── n01440764/
        │   ├── n01440764_10026.JPEG
        │   └── ...
        ├── n01443537/
        └── ...

    Returns:
        (is_valid, message)
    """
    if not os.path.isdir(root):
        return False, f"Directory does not exist: {root}"

    subdirs = [
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
    ]

    if len(subdirs) == 0:
        return False, f"No class subdirectories found in {root}"

    # Check that subdirectories contain images
    has_images = False
    for subdir in subdirs[:5]:  # Check first 5
        files = os.listdir(os.path.join(root, subdir))
        image_extensions = {".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG"}
        if any(
            os.path.splitext(f)[1] in image_extensions
            for f in files
        ):
            has_images = True
            break

    if not has_images:
        return False, "Subdirectories found but no image files detected"

    return True, (
        f"Valid ImageNet structure: {len(subdirs)} class directories found"
    )


def count_samples(root: str) -> Tuple[int, int]:
    """
    Count total images and classes in an ImageNet directory.

    Returns:
        (num_samples, num_classes)
    """
    if not os.path.isdir(root):
        return 0, 0

    subdirs = [
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
    ]
    num_classes = len(subdirs)
    num_samples = 0

    image_extensions = {".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG"}

    for subdir in subdirs:
        class_path = os.path.join(root, subdir)
        for f in os.listdir(class_path):
            if os.path.splitext(f)[1] in image_extensions:
                num_samples += 1

    return num_samples, num_classes


def print_dataset_info(train_root: str, val_root: str):
    """Print summary statistics for the dataset."""
    train_n, train_c = count_samples(train_root)
    val_n, val_c = count_samples(val_root)

    print("=" * 60)
    print("ImageNet-1K Dataset Summary")
    print("=" * 60)
    print(f"Training set:   {train_n:>8,} images across {train_c} classes")
    print(f"Validation set: {val_n:>8,} images across {val_c} classes")
    print("=" * 60)

    if train_n == 0 and val_n == 0:
        print("\n⚠️  No dataset found!")
        print("   Please set IMAGENET_TRAIN and IMAGENET_VAL environment")
        print("   variables, or update config.py with your paths.")
        print("\n   Example:")
        print('   export IMAGENET_TRAIN="/data/imagenet/train"')
        print('   export IMAGENET_VAL="/data/imagenet/val"')


def check_aria2c() -> bool:
    """Check if aria2c is available on the system."""
    try:
        subprocess.run(
            ["aria2c", "--version"],
            capture_output=True,
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def download_with_aria2c(
    url: str,
    output_dir: str,
    filename: str,
    num_connections: int = 16,
    cookie_file: Optional[str] = None,
) -> bool:
    """
    Download a file using aria2c with multi-threading and resume support.

    Args:
        url: The download URL.
        output_dir: Directory to save the file.
        filename: Output filename.
        num_connections: Number of parallel connections (default 16).
        cookie_file: Path to Netscape-format cookie file for authenticated
                     downloads from image-net.org.

    Returns:
        True if download succeeded, False otherwise.
    """
    if not check_aria2c():
        print("❌ aria2c not found. Install it with: sudo apt install aria2 -y")
        return False

    output_path = os.path.join(output_dir, filename)

    # Build aria2c command
    cmd = [
        "aria2c",
        "-x", str(num_connections),   # connections per file
        "-s", str(num_connections),   # split file into N chunks
        "-c",                          # continue/resume partial download
        "--dir", output_dir,
        "--out", filename,
        "--summary-interval=30",       # progress summary every 30s
        "--console-log-level=notice",
    ]

    # Add cookie file if provided (image-net.org requires login)
    if cookie_file and os.path.isfile(cookie_file):
        cmd.extend(["--load-cookies", cookie_file])
        print(f"   Using cookie file: {cookie_file}")
    elif cookie_file:
        print(f"   ⚠️  Cookie file not found: {cookie_file}")

    cmd.append(url)

    print(f"   Downloading: {url}")
    print(f"   Destination: {output_path}")
    print(f"   Connections: {num_connections}")

    try:
        subprocess.run(cmd, check=True)
        print(f"   ✅ Download complete: {output_path}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Download failed (exit code {e.returncode})")
        print(f"   Tip: If you see '403 Forbidden', make sure to provide")
        print(f"   a valid cookie file from your image-net.org login session.")
        return False


def download_imagenet(
    output_dir: str,
    cookie_file: Optional[str] = None,
    num_connections: int = 16,
    skip_train: bool = False,
    skip_val: bool = False,
) -> bool:
    """
    Download ImageNet-1K (ILSVRC 2012) train + val tar files using aria2c.

    Args:
        output_dir: Directory to save downloaded tar files.
        cookie_file: Path to Netscape-format cookie file for image-net.org auth.
        num_connections: Parallel connections per file.
        skip_train: Skip training set download.
        skip_val: Skip validation set download.

    Returns:
        True if all requested downloads succeeded.
    """
    os.makedirs(output_dir, exist_ok=True)

    if not check_aria2c():
        print("❌ aria2c is required. Install: sudo apt install aria2 -y")
        return False

    print("=" * 60)
    print("  ImageNet-1K Download (aria2c)")
    print("=" * 60)
    print(f"  Output: {output_dir}")
    print(f"  Connections/file: {num_connections}")
    print()

    success = True

    if not skip_train:
        train_file = os.path.join(output_dir, "ILSVRC2012_img_train.tar")
        if os.path.isfile(train_file):
            print(f"⏭️  Train file already exists, skipping: {train_file}")
        else:
            print("━" * 60)
            print("  [1/2] Downloading training set (~138 GB)...")
            print("━" * 60)
            if not download_with_aria2c(
                IMAGENET_TRAIN_URL,
                output_dir,
                "ILSVRC2012_img_train.tar",
                num_connections,
                cookie_file,
            ):
                success = False

    if not skip_val:
        val_file = os.path.join(output_dir, "ILSVRC2012_img_val.tar")
        if os.path.isfile(val_file):
            print(f"⏭️  Val file already exists, skipping: {val_file}")
        else:
            print("━" * 60)
            print("  [2/2] Downloading validation set (~6.3 GB)...")
            print("━" * 60)
            if not download_with_aria2c(
                IMAGENET_VAL_URL,
                output_dir,
                "ILSVRC2012_img_val.tar",
                num_connections,
                cookie_file,
            ):
                success = False

    print()
    if success:
        print("✅ All downloads complete.")
    else:
        print("⚠️  Some downloads failed. Check errors above.")

    return success
