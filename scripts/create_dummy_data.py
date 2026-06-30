#!/usr/bin/env python
"""
创建一个小型测试数据集用于验证流水线是否能正常运行。

该脚本生成随机噪声图片（或纯色图片），按照 ImageNet 目录结构组织，
可用于在不下载真实 ImageNet 的情况下测试代码流程。

用法:
    python scripts/create_dummy_data.py --output /tmp/dummy_imagenet --classes 10 --samples-per-class 20
"""

import os
import sys
import argparse
import random
from PIL import Image
import numpy as np

# ImageNet 前 N 个类别的 WNID（WordNet ID）
IMAGENET_WNIDS = [
    "n01440764", "n01443537", "n01484850", "n01491361", "n01494475",
    "n01496331", "n01498041", "n01514668", "n01514859", "n01518878",
    "n01530575", "n01531178", "n01532829", "n01534433", "n01537544",
    "n01558993", "n01560419", "n01580077", "n01582220", "n01592084",
    "n01601694", "n01608432", "n01614925", "n01616318", "n01622779",
    "n01629819", "n01630670", "n01631663", "n01632458", "n01632777",
]


def create_random_image(size: tuple = (224, 224)) -> Image.Image:
    """生成一张随机彩色噪声图片"""
    arr = np.random.randint(0, 256, (*size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def create_colored_image(size: tuple = (224, 224), class_idx: int = 0) -> Image.Image:
    """生成一张带类别特征的纯色图片（不同类别不同主色调）"""
    hue = (class_idx * 37) % 256  # 不同类别不同色调
    r = (hue * 3) % 256
    g = (hue * 5 + 85) % 256
    b = (hue * 7 + 170) % 256
    arr = np.full((*size, 3), [r, g, b], dtype=np.uint8)
    # 加一些噪声以模拟真实图片
    noise = np.random.randint(0, 30, (*size, 3), dtype=np.uint8)
    arr = np.clip(arr.astype(int) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def main():
    parser = argparse.ArgumentParser(
        description="创建小型测试数据集（ImageNet 目录结构）"
    )
    parser.add_argument("--output", type=str, default="./dummy_imagenet",
                        help="输出目录")
    parser.add_argument("--classes", type=int, default=10,
                        help="类别数量 (最多 1000)")
    parser.add_argument("--samples-per-class", type=int, default=50,
                        help="每个类别的图片数量")
    parser.add_argument("--size", type=int, default=224,
                        help="图片尺寸 (size x size)")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    num_classes = min(args.classes, len(IMAGENET_WNIDS))
    num_per_class = args.samples_per_class
    image_size = (args.size, args.size)

    train_dir = os.path.join(args.output, "train")
    val_dir = os.path.join(args.output, "val")

    print("=" * 60)
    print("  创建 ImageNet 测试数据集")
    print("=" * 60)
    print(f"  输出目录:     {args.output}")
    print(f"  类别数量:     {num_classes}")
    print(f"  每类样本数:   {num_per_class}")
    print(f"  图片尺寸:     {args.size}x{args.size}")
    print("=" * 60)

    # ---- 训练集 ----
    print("\n生成训练集...")
    for i, wnid in enumerate(IMAGENET_WNIDS[:num_classes]):
        class_dir = os.path.join(train_dir, wnid)
        os.makedirs(class_dir, exist_ok=True)

        for j in range(num_per_class):
            img = create_colored_image(image_size, class_idx=i)
            img_path = os.path.join(class_dir, f"{wnid}_{j:05d}.JPEG")
            img.save(img_path, "JPEG", quality=85)

        print(f"  [{i+1:3d}/{num_classes}] {wnid} → {num_per_class} 张图片")

    train_total = num_classes * num_per_class
    print(f"  训练集总计: {train_total} 张图片, {num_classes} 个类别")

    # ---- 验证集 (量少一些) ----
    print("\n生成验证集...")
    val_per_class = max(2, num_per_class // 5)
    for i, wnid in enumerate(IMAGENET_WNIDS[:num_classes]):
        class_dir = os.path.join(val_dir, wnid)
        os.makedirs(class_dir, exist_ok=True)

        for j in range(val_per_class):
            img = create_colored_image(image_size, class_idx=i)
            img_path = os.path.join(class_dir, f"{wnid}_val_{j:05d}.JPEG")
            img.save(img_path, "JPEG", quality=85)

        print(f"  [{i+1:3d}/{num_classes}] {wnid} → {val_per_class} 张图片")

    val_total = num_classes * val_per_class
    print(f"  验证集总计: {val_total} 张图片, {num_classes} 个类别")

    # ---- 校验 ----
    print("\n" + "=" * 60)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data.download import validate_imagenet_structure, print_dataset_info

    train_ok, train_msg = validate_imagenet_structure(train_dir)
    val_ok, val_msg = validate_imagenet_structure(val_dir)

    print(f"训练集校验: {'✅' if train_ok else '❌'} {train_msg}")
    print(f"验证集校验: {'✅' if val_ok else '❌'} {val_msg}")
    print()

    print_dataset_info(train_dir, val_dir)

    print(f"\n✅ 测试数据集创建完成!")
    print(f"\n使用以下命令运行流水线:")
    print(f"  python pipeline.py --train {train_dir} --val {val_dir} --device cpu")
    print(f"\n或设置环境变量:")
    print(f"  export IMAGENET_TRAIN=\"{train_dir}\"")
    print(f"  export IMAGENET_VAL=\"{val_dir}\"")


if __name__ == "__main__":
    main()
