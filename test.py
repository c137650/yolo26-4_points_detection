"""
YOLO26 4 角点检测 - 测试可视化脚本 (v2.0 修复版)

修复: ultralytics warmup 报 "GET was unable to find an engine"
      原因: yolo26 后端用 end2end 模式, warmup 时 args 不全
      修法: predict 时显式指定 task='pose', batch=1, 单图路径而非 list

使用:
    python test.py                              # 默认从 val 抽 8 张
    python test.py --n 16                       # 抽 16 张
    python test.py --weights last.pt            # 用 last.pt (训中的)
    python test.py --source E:\some\img.jpg     # 抽 1 张
    python test.py --source test_imgs/          # 从指定目录抽
    python test.py --conf 0.3                   # 调低置信度
    python test.py --save_dir vis/              # 自定义输出
"""

import os
import glob
import random
import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO

# ===== 14 类 BGR 颜色 (蓝方冷色, 红方暖色) =====
COLORS_BGR = {
    0: (255, 80,  0),   # B1
    1: (255, 140, 0),   # B2
    2: (220, 200, 0),   # B3
    3: (140, 220, 0),   # B4
    4: (60,  200, 0),   # B5
    5: (0,   180, 100), # BO
    6: (0,   200, 200), # BS
    7: (200, 0,   255), # R1 紫红
    8: (180, 0,   220), # R2
    9: (140, 0,   200), # R3
    10:(100, 0,   180), # R4
    11:(60,  0,   150), # R5
    12:(40,  0,   120), # RO
    13:(0,   0,   200), # RS
}

CLASS_NAMES = ['B1', 'B2', 'B3', 'B4', 'B5', 'BO', 'BS',
               'R1', 'R2', 'R3', 'R4', 'R5', 'RO', 'RS']

# ===== 默认路径 =====
DEFAULT_WEIGHTS = (
    r"E:\绁炵粡缃戠粶2.0\鑷瀯瑙嗚\yolo26\runs\pose\armor_4kpt_cpu\weights\best.pt"
)
DEFAULT_VAL_TXT = r"E:\神经网络2.0\dataset\XJTLU_YOLO26_4KPT\val.txt"


def draw_armor(img, bbox, keypoints, cls, conf):
    """画 1 个装甲板: bbox + 4 角点 + 类别 + 顺序连线"""
    x1, y1, x2, y2 = map(int, bbox)
    color = COLORS_BGR.get(int(cls), (0, 255, 0))
    name = CLASS_NAMES[int(cls)] if int(cls) < len(CLASS_NAMES) else f"cls{int(cls)}"

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    pts_list = []
    for i, (x, y) in enumerate(keypoints):
        x, y = int(x), int(y)
        cv2.circle(img, (x, y), 6, color, -1)
        cv2.circle(img, (x, y), 8, (0, 0, 0), 1)
        cv2.putText(img, str(i + 1), (x + 10, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        pts_list.append([x, y])

    if len(pts_list) == 4:
        pts = np.array(pts_list, dtype=np.int32)
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

    label = f"{name} {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
    cv2.putText(img, label, (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def collect_images(args):
    """根据 --source 决定图片来源"""
    if args.source is None:
        if not os.path.exists(DEFAULT_VAL_TXT):
            raise FileNotFoundError(f"val.txt 不存在: {DEFAULT_VAL_TXT}")
        with open(DEFAULT_VAL_TXT, "r", encoding="utf-8") as f:
            all_imgs = [ln.strip() for ln in f if ln.strip()]
        # ★ 默认不固定种子, 每次都随机
        if args.seed is not None:
            random.seed(args.seed)
        return random.sample(all_imgs, min(args.n, len(all_imgs)))

    if not os.path.exists(args.source):
        raise FileNotFoundError(f"source 不存在: {args.source}")
    if os.path.isdir(args.source):
        imgs = sorted(glob.glob(os.path.join(args.source, "*.jpg"))) \
             + sorted(glob.glob(os.path.join(args.source, "*.png")))
        if not imgs:
            raise FileNotFoundError(f"目录下没图: {args.source}")
        return random.sample(imgs, min(args.n, len(imgs)))
    return [args.source]


def predict_one(model, img_path, conf, imgsz):
    """
    推理单张图 - 避免 ultralytics warmup 兼容 bug
    修复: 不传 batch=, 不传 task=, 让 predictor 用默认
    """
    results = model.predict(
        source=img_path,
        conf=conf,
        imgsz=imgsz,
        verbose=False,
        device="cpu",
        # ★ 关键: 单图路径而非 list, 避免 batch 维度问题
    )
    return results[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS,
                        help="模型权重 (best.pt / last.pt)")
    parser.add_argument("--source", type=str, default=None,
                        help="图片来源 (默认 val.txt 随机抽)")
    parser.add_argument("--n", type=int, default=8, help="抽几张 (默认 8)")
    parser.add_argument("--conf", type=float, default=0.04, help="置信度阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="推理尺寸")
    parser.add_argument("--seed", type=int, default=None, help="随机种子 (默认不固定, 每次都随机)")
    parser.add_argument("--save_dir", type=str, default=None, help="自定义输出目录")
    parser.add_argument("--no_save", action="store_true", help="不保存图")
    args = parser.parse_args()

    # 1) 加载模型
    if not os.path.exists(args.weights):
        print(f"❌ 模型不存在: {args.weights}")
        print("   提示: 是否还在训练? 等 best.pt 出现后再跑")
        return
    print(f"📦 加载模型: {args.weights}")
    model = YOLO(args.weights)

    # 2) 抽图
    sample = collect_images(args)
    print(f"🖼️  抽 {len(sample)} 张图")
    if args.source is None:
        print(f"   来源: val.txt (seed={args.seed})")
    else:
        print(f"   来源: {args.source}")

    # 3) 输出目录
    if args.save_dir is None:
        weights_dir = os.path.dirname(args.weights)
        runs_dir = os.path.dirname(weights_dir)
        args.save_dir = os.path.join(runs_dir, "test_vis")
    if not args.no_save:
        os.makedirs(args.save_dir, exist_ok=True)
        print(f"📁 输出目录: {args.save_dir}")
    print(f"⚙️  conf={args.conf}, imgsz={args.imgsz}")
    print()

    # 4) 推理 + 计时
    total_t = 0.0
    total_det = 0
    rows = []
    for i, img_path in enumerate(sample, 1):
        try:
            t0 = time.time()
            r = predict_one(model, img_path, args.conf, args.imgsz)
            dt = time.time() - t0
            total_t += dt
        except Exception as e:
            print(f"  ⚠️  跳过 {os.path.basename(img_path)}: {e}")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"  ⚠️  跳过 {img_path} (读不到)")
            continue

        n = 0
        if r.boxes is not None and len(r.boxes) > 0:
            n = len(r.boxes)
            for j in range(n):
                bbox = r.boxes.xyxy[j].cpu().numpy()
                cls = int(r.boxes.cls[j].cpu().numpy())
                conf = float(r.boxes.conf[j].cpu().numpy())
                kpts = (r.keypoints.xy[j].cpu().numpy()
                        if r.keypoints is not None else np.zeros((4, 2)))
                draw_armor(img, bbox, kpts, cls, conf)
                rows.append(
                    f"  {os.path.basename(img_path)} | cls={cls} conf={conf:.2f} | "
                    f"kpt1=({kpts[0][0]:.1f},{kpts[0][1]:.1f}) "
                    f"kpt2=({kpts[1][0]:.1f},{kpts[1][1]:.1f}) "
                    f"kpt3=({kpts[2][0]:.1f},{kpts[2][1]:.1f}) "
                    f"kpt4=({kpts[3][0]:.1f},{kpts[3][1]:.1f})"
                )

        total_det += n
        if not args.no_save:
            out = os.path.join(args.save_dir, f"{i:02d}_{os.path.basename(img_path)}")
            cv2.imwrite(out, img)
        fps = 1.0 / dt if dt > 0 else 0
        print(f"  [{i:02d}/{len(sample)}] {os.path.basename(img_path)}  "
              f"检测 {n:2d} 个  耗时 {dt*1000:5.1f}ms  ({fps:5.1f} FPS)")

    if rows:
        print()
        print("=" * 50)
        print("🔍 关键点坐标 (供 PnP 调参参考):")
        print("=" * 50)
        for r in rows:
            print(r)

    print()
    print("=" * 50)
    print(f"✅ 测试完成")
    print(f"   总图: {len(sample)} 张")
    print(f"   总检测: {total_det} 个")
    if total_t > 0:
        print(f"   平均 FPS: {len(sample) / total_t:.1f}")
        print(f"   平均耗时: {total_t / len(sample) * 1000:.1f} ms/图")
    if not args.no_save:
        print(f"   可视化: {args.save_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
