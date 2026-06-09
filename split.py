"""
XJTLU YOLO26 4 角点数据集 train/val 划分脚本 (v2.0)

依赖:
    必须先跑 convert_xjtlu_to_yolo26pose.py 生成:
    E:\神经网络2.0\dataset\XJTLU_YOLO26_4KPT\

使用:
    python split.py
"""

import os
import glob
import random

# ===== 路径配置 (v2.0: 指向转换后的新目录) =====
DATASET_ROOT = r"E:\神经网络2.0\dataset\XJTLU_YOLO26_4KPT"
IMAGES_DIR = os.path.join(DATASET_ROOT, "images")
LABELS_DIR = os.path.join(DATASET_ROOT, "labels")

TRAIN_RATIO = 0.85
SEED = 42
RANDOM_SPLIT = True


def main():
    if not os.path.isdir(IMAGES_DIR):
        print(f"❌ images 目录不存在: {IMAGES_DIR}")
        print(f"   请先跑 convert_xjtlu_to_yolo26pose.py")
        return
    if not os.path.isdir(LABELS_DIR):
        print(f"❌ labels 目录不存在: {LABELS_DIR}")
        print(f"   请先跑 convert_xjtlu_to_yolo26pose.py")
        return

    all_imgs = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")))
    print(f"📷 扫描到 {len(all_imgs)} 张图片")

    valid = []
    skipped = 0
    for img in all_imgs:
        stem = os.path.splitext(os.path.basename(img))[0]
        lbl = os.path.join(LABELS_DIR, f"{stem}.txt")
        if os.path.exists(lbl):
            valid.append(img)
        else:
            skipped += 1
    print(f"   有效 (有标签): {len(valid)} 张")
    print(f"   跳过 (无标签): {skipped} 张")

    if not valid:
        print("❌ 没有有效样本")
        return

    if RANDOM_SPLIT:
        random.seed(SEED)
        random.shuffle(valid)
    n_train = int(len(valid) * TRAIN_RATIO)
    train_imgs = valid[:n_train]
    val_imgs = valid[n_train:]

    train_txt = os.path.join(DATASET_ROOT, "train.txt")
    val_txt = os.path.join(DATASET_ROOT, "val.txt")

    with open(train_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(train_imgs) + "\n")
    with open(val_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(val_imgs) + "\n")

    print()
    print(f"✅ 划分完成 (seed={SEED}, train_ratio={TRAIN_RATIO})")
    print(f"   训练集: {len(train_imgs)} 张 → {train_txt}")
    print(f"   验证集: {len(val_imgs)} 张 → {val_txt}")
    print()
    print(f"   接下来: 修改 xjtlu_4kpt.yaml 中的 path → {DATASET_ROOT}")


if __name__ == "__main__":
    main()
