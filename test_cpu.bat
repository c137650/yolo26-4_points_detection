@echo off
REM YOLO26 4 角点检测 - 测试脚本 (一键跑)
REM 默认从 val 抽 8 张, 用 best.pt

cd /d E:\神经网络2.0\自瞄视觉\yolo26

echo ====================================
echo  YOLO26 4 角点 - 测试可视化
echo ====================================
echo.

REM 默认: 抽 8 张 + 0.5 置信度
python test.py --n 8 --conf 0.5

echo.
echo ====================================
echo  训练中监控, 用 last.pt:
echo  python test.py --weights ...\weights\last.pt --n 8
echo.
echo  抽 16 张低置信度:
echo  python test.py --n 16 --conf 0.3
echo ====================================
pause
