"""
XJTLU 四角点数据集 → YOLO26-pose 格式转换脚本 (v2.0 修复版)

XJTLU 原始格式 (13 列/行, 可能多行):
    cls cx cy w h x1 y1 x2 y2 x3 y3 x4 y4
    (4 角点，无 visibility，可能多目标多行)

YOLO26-pose 格式 (17 列/行):
    cls cx cy w h x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4
    (4 角点 + 4 个 visibility，v=1 表示关键点可见)

修复 (v2.0):
    1. 列数 12 → 13 (实际)
    2. 处理多行 (多目标)
    3. ★ 输出到独立目录, 不动原文件

使用:
    python convert_xjtlu_to_yolo26pose.py
"""

import os
import glob
import shutil

# ===== 路径配置 =====
DATASET_ROOT = r"E:\神经网络2.0\dataset\2023年西交利物浦GMaster战队部分内录和所有数据集\四点格式数据集\XJTLU_2023_Keypoints_ALL"
SRC_LABELS = os.path.join(DATASET_ROOT, "labels")
SRC_IMAGES = os.path.join(DATASET_ROOT, "images")

# 输出到独立目录 (不覆盖原文件)
DST_ROOT = r"E:\神经网络2.0\dataset\XJTLU_YOLO26_4KPT"
DST_IMAGES = os.path.join(DST_ROOT, "images")
DST_LABELS = os.path.join(DST_ROOT, "labels")


def convert_line(v: list[str]) -> str:
    """转换单行 (13 列 → 17 列)"""
    cls = v[0]
    box = v[1:5]                              # cx cy w h
    kpts = []
    for i in range(4):
        kpts.extend([v[5 + 2 * i],            # xi
                     v[5 + 2 * i + 1],        # yi
                     "1"])                    # vis=1
    return " ".join([cls] + box + kpts)


def main():
    # 0) 检查原目录
    if not os.path.isdir(SRC_LABELS):
        print(f"❌ 原 labels 目录不存在: {SRC_LABELS}")
        return
    if not os.path.isdir(SRC_IMAGES):
        print(f"❌ 原 images 目录不存在: {SRC_IMAGES}")
        return

    # 1) 创建独立输出目录 (不覆盖原文件)
    if os.path.exists(DST_ROOT):
        print(f"⚠️  输出目录已存在: {DST_ROOT}")
        print(f"   将清空后重建 (不会动原文件)")
        shutil.rmtree(DST_ROOT)
    os.makedirs(DST_IMAGES, exist_ok=True)
    os.makedirs(DST_LABELS, exist_ok=True)
    print(f"📁 输出目录: {DST_ROOT}")
    print(f"   images → {DST_IMAGES}")
    print(f"   labels → {DST_LABELS}")
    print()

    # 2) 收集原 label 文件
    src_txts = sorted(glob.glob(os.path.join(SRC_LABELS, "*.txt")))
    print(f"📄 原 labels: {len(src_txts)} 个")

    # 3) 收集原 image 文件 (用于复制)
    src_imgs = sorted(glob.glob(os.path.join(SRC_IMAGES, "*.jpg")))
    print(f"🖼️  原 images: {len(src_imgs)} 张")
    print()

    # 4) 转换 label
    print("🔄 转换 label (13 列 → 17 列)...")
    ok, fail, skipped = 0, 0, 0
    for txt in src_txts:
        stem = os.path.splitext(os.path.basename(txt))[0]
        with open(txt, "r", encoding="utf-8") as f:
            raw_lines = [ln.strip() for ln in f if ln.strip()]

        new_lines = []
        bad = False
        for line in raw_lines:
            v = line.split()
            if len(v) != 13:
                # 不是 13 列 → 跳过
                bad = True
                continue
            new_lines.append(convert_line(v) + "\n")

        if bad or not new_lines:
            skipped += 1
            continue

        with open(os.path.join(DST_LABELS, f"{stem}.txt"), "w", encoding="utf-8") as f:
            f.writelines(new_lines)
        ok += 1

    print(f"   ✅ 成功: {ok} 个")
    print(f"   ⚠️  跳过: {skipped} 个 (列数异常或空)")
    print()

    # 5) 复制 images
    print("🖼️  复制 images 到输出目录...")
    img_copied = 0
    for img in src_imgs:
        dst = os.path.join(DST_IMAGES, os.path.basename(img))
        if not os.path.exists(dst):
            shutil.copy2(img, dst)
            img_copied += 1
    print(f"   ✅ 复制: {img_copied} 张")
    print()

    # 6) 校验
    print("🔍 校验...")
    sample = os.path.join(DST_LABELS, "1.txt")
    if os.path.exists(sample):
        with open(sample, "r") as f:
            sample_line = f.readline().strip()
            n = len(sample_line.split())
            print(f"   样本 (labels/1.txt):")
            print(f"   {sample_line[:80]}...")
            print(f"   列数 = {n} (期望 17: {'✅' if n == 17 else '❌'})")

    print()
    print("=" * 50)
    print(f"✅ 转换完成")
    print(f"   输出根目录: {DST_ROOT}")
    print(f"   接下来: 修改 split.py 中的 DATASET_ROOT → {DST_ROOT}")
    print("=" * 50)


if __name__ == "__main__":
    main()
