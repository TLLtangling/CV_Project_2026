#!/bin/bash
# ============================================================================
# ImageNet-1K 数据准备脚本 (下载 + 解压 + 整理)
# ============================================================================
#
# 使用方法:
#
#   方式一：已有 tar 文件（跳过下载）
#     bash scripts/setup_imagenet.sh /path/to/downloads /path/to/output
#
#   方式二：自动下载 + 解压（推荐，aria2c 16 线程加速）
#     bash scripts/setup_imagenet.sh --download /root/autodl-tmp/imagenet
#
#   方式三：下载 + 解压 + 自动运行 Pipeline（一键式）
#     bash scripts/setup_imagenet.sh --download --run /root/autodl-tmp/imagenet
#
#   例如:
#     # 仅解压（已有 tar）
#     bash scripts/setup_imagenet.sh /root/autodl-tmp/dl /root/autodl-tmp/imagenet
#
#     # 自动下载 + 解压（推荐）
#     bash scripts/setup_imagenet.sh --download /root/autodl-tmp/imagenet
#
#   最终数据位置: /root/autodl-tmp/imagenet/
#     ├── train/
#     │   ├── n01440764/
#     │   ├── n01443537/
#     │   └── ... (共 1000 个类别文件夹)
#     └── val/
#         ├── n01440764/
#         └── ... (共 1000 个类别文件夹)
#
# ============================================================================

set -e

# ---- 官方下载链接 ----
TRAIN_URL="https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_train.tar"
VAL_URL="https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar"

# ---- 默认参数 ----
DO_DOWNLOAD=false
DO_RUN=false
NUM_CONNECTIONS=16

# ---- 解析参数 ----
while [[ $# -gt 0 ]]; do
    case "$1" in
        --download)
            DO_DOWNLOAD=true
            shift
            ;;
        --connections)
            NUM_CONNECTIONS="$2"
            shift 2
            ;;
        --run)
            DO_RUN=true
            shift
            ;;
        *)
            break
            ;;
    esac
done

# 剩下的是位置参数
if [ "$DO_DOWNLOAD" = true ]; then
    # 下载模式: 只有 1 个参数（输出目录）或 2 个（下载目录 + 输出目录）
    if [ "$#" -eq 1 ]; then
        OUTPUT_DIR="$1"
        DOWNLOAD_DIR="${OUTPUT_DIR}/_downloads"
    elif [ "$#" -eq 2 ]; then
        DOWNLOAD_DIR="$1"
        OUTPUT_DIR="$2"
    else
        echo "用法: $0 --download [下载目录] <输出目录>"
        echo "示例: $0 --download /root/autodl-tmp/imagenet"
        exit 1
    fi
else
    # 纯解压模式: 2 个参数
    if [ "$#" -lt 2 ]; then
        echo "用法: $0 <下载目录(含tar文件)> <输出目录>"
        echo "      $0 --download <输出目录>"
        echo "示例: $0 /root/autodl-tmp/dl /root/autodl-tmp/imagenet"
        echo "示例: $0 --download /root/autodl-tmp/imagenet"
        exit 1
    fi
    DOWNLOAD_DIR="$1"
    OUTPUT_DIR="$2"
fi

TRAIN_TAR="${DOWNLOAD_DIR}/ILSVRC2012_img_train.tar"
VAL_TAR="${DOWNLOAD_DIR}/ILSVRC2012_img_val.tar"
TRAIN_DIR="${OUTPUT_DIR}/train"
VAL_DIR="${OUTPUT_DIR}/val"

# ====================================================================
#  Phase 0: 下载（如果启用 --download）
# ====================================================================

if [ "$DO_DOWNLOAD" = true ]; then
    echo "=============================================="
    echo "  ImageNet-1K 下载 + 数据准备"
    echo "=============================================="
    echo "输出目录: ${OUTPUT_DIR}"
    echo "下载缓存: ${DOWNLOAD_DIR}"
    echo "连接数:   ${NUM_CONNECTIONS}"
    echo ""

    mkdir -p "${DOWNLOAD_DIR}"

    # 检查 aria2c
    if ! command -v aria2c &> /dev/null; then
        echo "❌ 错误: 未找到 aria2c，请先安装:"
        echo "   sudo apt install aria2 -y"
        exit 1
    fi
    echo "✅ aria2c 已就绪"

    # --- 下载训练集 ---
    # 注意: aria2c 用 fallocate 预分配磁盘空间，所以即使没下完文件也存在。
    # .aria2 控制文件存在 = 下载未完成，需要续传。
    if [ -f "${TRAIN_TAR}" ] && [ ! -f "${TRAIN_TAR}.aria2" ]; then
        echo ""
        echo "⏭️  训练集已下载完成 ($(du -sh "${TRAIN_TAR}" | cut -f1))，跳过下载"
    else
        if [ -f "${TRAIN_TAR}" ] && [ -f "${TRAIN_TAR}.aria2" ]; then
            echo ""
            echo "⏳ 训练集下载中断，断点续传..."
        fi
        echo ""
        echo "=============================================="
        echo "  [下载 1/2] 训练集 (~138 GB)"
        echo "  ⚠️  这可能需要 15-30 分钟（取决于带宽）"
        echo "=============================================="

        ARIA2_ARGS=(
            -x "${NUM_CONNECTIONS}"
            -s "${NUM_CONNECTIONS}"
            -c
            --dir "${DOWNLOAD_DIR}"
            --out "ILSVRC2012_img_train.tar"
            --summary-interval=30
            --console-log-level=notice
            "${TRAIN_URL}"
        )

        aria2c "${ARIA2_ARGS[@]}"
        echo "✅ 训练集下载完成 ($(du -sh "${TRAIN_TAR}" | cut -f1))"
    fi

    # --- 下载验证集 ---
    if [ -f "${VAL_TAR}" ] && [ ! -f "${VAL_TAR}.aria2" ]; then
        echo ""
        echo "⏭️  验证集已下载完成 ($(du -sh "${VAL_TAR}" | cut -f1))，跳过下载"
    else
        if [ -f "${VAL_TAR}" ] && [ -f "${VAL_TAR}.aria2" ]; then
            echo ""
            echo "⏳ 验证集下载中断，断点续传..."
        fi
        echo ""
        echo "=============================================="
        echo "  [下载 2/2] 验证集 (~6.3 GB)"
        echo "=============================================="

        ARIA2_ARGS=(
            -x "${NUM_CONNECTIONS}"
            -s "${NUM_CONNECTIONS}"
            -c
            --dir "${DOWNLOAD_DIR}"
            --out "ILSVRC2012_img_val.tar"
            --summary-interval=30
            --console-log-level=notice
            "${VAL_URL}"
        )

        aria2c "${ARIA2_ARGS[@]}"
        echo "✅ 验证集下载完成 ($(du -sh "${VAL_TAR}" | cut -f1))"
    fi

    echo ""
    echo "=============================================="
    echo "  ✅ 所有文件下载完成，开始解压..."
    echo "=============================================="
fi

# ---- 检查输入文件 ----
echo ""
echo "=============================================="
echo "  ImageNet-1K 数据准备"
echo "=============================================="
echo "下载目录: ${DOWNLOAD_DIR}"
echo "输出目录: ${OUTPUT_DIR}"
echo ""

if [ ! -f "${TRAIN_TAR}" ]; then
    echo "❌ 错误: 找不到训练集文件 ${TRAIN_TAR}"
    echo "   提示: 使用 --download 自动下载:"
    echo "     bash $0 --download ${OUTPUT_DIR}"
    exit 1
fi

if [ ! -f "${VAL_TAR}" ]; then
    echo "❌ 错误: 找不到验证集文件 ${VAL_TAR}"
    echo "   提示: 使用 --download 自动下载:"
    echo "     bash $0 --download ${OUTPUT_DIR}"
    exit 1
fi

echo "✅ 找到训练集: $(du -sh "${TRAIN_TAR}" | cut -f1)"
echo "✅ 找到验证集: $(du -sh "${VAL_TAR}" | cut -f1)"

# ---- 1. 解压训练集（流式，不产生中间文件，节省磁盘） ----
echo ""
echo "=============================================="
echo "  [1/3] 解压训练集 (流式解压，无需临时空间)..."
echo "=============================================="

mkdir -p "${TRAIN_DIR}"

# 训练集 tar 中包含 1000 个 .tar 文件，每个对应一个类别
# 使用流式解压：逐类别从主 tar 中读出，管道传给内层 tar，直接解压到目标目录
# 这样避免了先解压 1000 个中间 .tar 文件，峰值磁盘占用大幅降低
echo "  逐类别流式解压 (共 1000 个类别) ..."
CLASS_COUNT=0
tar -tf "${TRAIN_TAR}" | grep '\.tar$' | while read -r class_tar_member; do
    class_name=$(basename "${class_tar_member}" .tar)
    mkdir -p "${TRAIN_DIR}/${class_name}"
    tar -xf "${TRAIN_TAR}" --to-stdout "${class_tar_member}" 2>/dev/null | \
        tar -xf - -C "${TRAIN_DIR}/${class_name}/" 2>/dev/null
    CLASS_COUNT=$((CLASS_COUNT + 1))
    # 每 100 个类别打印一次进度
    if [ $((CLASS_COUNT % 100)) -eq 0 ]; then
        echo "    ... ${CLASS_COUNT}/1000 类别完成"
    fi
done
echo "    ✅ 全部 1000 个类别解压完成"

TRAIN_COUNT=$(find "${TRAIN_DIR}" -type f | wc -l)
TRAIN_CLASSES=$(ls -1 "${TRAIN_DIR}" | wc -l)
echo "  训练集: ${TRAIN_COUNT} 张图片, ${TRAIN_CLASSES} 个类别"

# ---- 2. 解压验证集 ----
echo ""
echo "=============================================="
echo "  [2/3] 解压验证集..."
echo "=============================================="

mkdir -p "${VAL_DIR}"
VAL_TMP="${OUTPUT_DIR}/val_tmp"
mkdir -p "${VAL_TMP}"

echo "  解压验证集到临时目录..."
tar -xf "${VAL_TAR}" -C "${VAL_TMP}"

# 验证集默认所有图片在同一目录，需要按标签分到对应类别文件夹
# 使用训练集目录的 WNID 列表来确定验证集类别顺序（无需网络）
# ImageNet 验证集: 50,000 张图片, 按 WNID 排序, 每类 50 张
echo "  整理验证集图片到类别子目录（基于训练集 WNID 顺序）..."
python3 -c "
import os

val_dir = '${VAL_TMP}'
output_dir = '${VAL_DIR}'
train_dir = '${TRAIN_DIR}'

# 从训练集获取排序后的 WNID 列表（标准 ImageNet 类别顺序）
wnids = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])

if len(wnids) != 1000:
    print(f'警告: 训练集 WNID 数量为 {len(wnids)}，预期 1000')

# 获取排序后的验证集图片列表
images = sorted([f for f in os.listdir(val_dir) if f.endswith(('.JPEG', '.jpg', '.jpeg', '.png', '.PNG'))])

print(f'验证集图片总数: {len(images)}')
print(f'训练集类别数: {len(wnids)}')

if len(images) == 50000 and len(wnids) == 1000:
    print('正在将验证集图片按类别组织...')
    for i, img_name in enumerate(images):
        class_idx = i // 50  # 每 50 张一个类别
        wnid = wnids[class_idx]
        class_dir = os.path.join(output_dir, wnid)
        os.makedirs(class_dir, exist_ok=True)
        src = os.path.join(val_dir, img_name)
        dst = os.path.join(class_dir, img_name)
        os.rename(src, dst)
        if (i + 1) % 10000 == 0:
            print(f'  已处理 {i+1}/50000 张...')
    print('验证集整理完成')
else:
    print(f'图片数量或类别数不匹配 (图片: {len(images)}, 类别: {len(wnids)}), 保持扁平结构')
    for img_name in images:
        src = os.path.join(val_dir, img_name)
        dst = os.path.join(output_dir, img_name)
        os.rename(src, dst)
"

# 清理
rm -rf "${VAL_TMP}"

VAL_COUNT=$(find "${VAL_DIR}" -type f | wc -l)
VAL_CLASSES=$(ls -1 "${VAL_DIR}" | wc -l)
echo "  验证集: ${VAL_COUNT} 张图片, ${VAL_CLASSES} 个类别"

# ---- 3. 校验 ----
echo ""
echo "=============================================="
echo "  [3/3] 校验目录结构..."
echo "=============================================="

python3 -c "
import os, sys
sys.path.insert(0, '$(dirname "$(dirname "$(realpath "$0")")")')
from src.data.download import validate_imagenet_structure, print_dataset_info

train_ok, train_msg = validate_imagenet_structure('${TRAIN_DIR}')
val_ok, val_msg = validate_imagenet_structure('${VAL_DIR}')

print(f'训练集: {\"✅\" if train_ok else \"❌\"} {train_msg}')
print(f'验证集: {\"✅\" if val_ok else \"❌\"} {val_msg}')

print_dataset_info('${TRAIN_DIR}', '${VAL_DIR}')
"

echo ""
echo "=============================================="
echo "  ✅ 数据准备完成!"
echo "=============================================="
echo ""
echo "数据路径（config.py 已默认指向这里）:"
echo "  训练集: ${TRAIN_DIR}"
echo "  验证集: ${VAL_DIR}"
echo ""

# ====================================================================
#  Phase 4: 自动运行 Pipeline（如果启用 --run）
# ====================================================================

if [ "$DO_RUN" = true ]; then
    # 设置环境变量，确保 pipeline 使用刚解压的数据
    export IMAGENET_TRAIN="${TRAIN_DIR}"
    export IMAGENET_VAL="${VAL_DIR}"

    # 切回项目根目录
    PROJECT_ROOT="$(dirname "$(dirname "$(realpath "$0")")")"
    cd "${PROJECT_ROOT}"

    echo "=============================================="
    echo "  🚀 自动启动 Label-Noise Detection Pipeline"
    echo "=============================================="
    echo ""
    echo "训练集: ${IMAGENET_TRAIN}"
    echo "验证集: ${IMAGENET_VAL}"
    echo ""

    python pipeline.py \
        --train "${IMAGENET_TRAIN}" \
        --val "${IMAGENET_VAL}" \
        --output "${PROJECT_ROOT}/outputs" \
        --device cuda

    echo ""
    echo "=============================================="
    echo "  ✅ Pipeline 运行完成!"
    echo "=============================================="
    echo "  结果目录: ${PROJECT_ROOT}/outputs/results"
else
    echo "如需自定义，设置环境变量:"
    echo "  export IMAGENET_TRAIN=\"${TRAIN_DIR}\""
    echo "  export IMAGENET_VAL=\"${VAL_DIR}\""
    echo ""
    echo "然后运行:"
    echo "  python pipeline.py"
    echo ""
    echo "或一键下载+解压+运行:"
    echo "  bash $0 --download --run ${OUTPUT_DIR}"
fi
