@echo off
REM YOLO26n-pose-4kpt 训练脚本 (v2.0 修复版)
REM 路径: E:\神经网络2.0\自瞄视觉\yolo26\train_cpu.bat

REM ★ 固定项目根目录 (绝对路径, 不依赖 cd)
set "YOLO_DIR=E:\神经网络2.0\自瞄视觉\yolo26"
set "RUNS_DIR=%YOLO_DIR%\runs\pose"

cd /d "%YOLO_DIR%"

echo ====================================
echo  YOLO26n-pose-4kpt 训练 (CPU 模式)
echo  项目目录: %YOLO_DIR%
echo  输出目录: %RUNS_DIR%\armor_4kpt_cpu
echo ====================================
echo.

REM 1) 检查依赖
python -c "import ultralytics" 2>nul
if errorlevel 1 (
    echo [警告] ultralytics 未安装, 正在安装...
    pip install ultralytics
)

echo.
echo [步骤 1/3] 转换 XJTLU label 格式 (13列 -> 17列)
python convert_xjtlu_to_yolo26pose.py
if errorlevel 1 goto :error

echo.
echo [步骤 2/3] 划分 train/val (85%% / 15%%)
python split.py
if errorlevel 1 goto :error

echo.
echo [步骤 3/3] 开始训练
yolo pose train ^
  model=yolo26n-pose-4kpt.yaml ^
  data=xjtlu_4kpt.yaml ^
  pretrained=yolo26n-pose.pt ^
  epochs=100 ^
  imgsz=640 ^
  device=cpu ^
  batch=8 ^
  workers=0 ^
  project="%RUNS_DIR%" ^
  name=armor_4kpt_cpu ^
  exist_ok=True

goto :end

:error
echo.
echo [错误] 训练中断

:end
echo.
echo ====================================
echo  训练完成
echo  模型: %RUNS_DIR%\armor_4kpt_cpu\weights\best.pt
echo ====================================
pause
