# GuitarPlay2Tab

基于计算机视觉的吉他演奏视频分析系统，将左手按弦位置映射到指板 **12 个品位分区（Zone）**，为吉他 Tab 谱自动生成提供视觉基础。

> 课程实验报告：[`docs/experiment_report.pdf`](docs/experiment_report.pdf)  
> 作者：王钰泽（3023244166）

---

## 项目简介

视觉模块包含经典检测与 YOLO 检测两条路线。PyQt6 界面支持逐帧 Pose 推理，OBB 裁剪与 Pose 的两阶段实现位于独立模块。

| 路线 | 核心技术 | 适用场景 |
|------|----------|----------|
| **经典 CV 管线** | Canny + LSD + RANSAC + LightGlue 跟踪 + MediaPipe 手部 | 无需 GPU、可解释性强 |
| **深度学习管线** | YOLOv8-OBB（指板）+ YOLOv8-Pose（品丝关键点）→ 12 Zone | 精度更高、实时性更好 |

音频转 MIDI 模块基于 [basic_pitch_torch](https://github.com/gudgud96/basic-pitch-torch)；跨帧指板跟踪使用 [LightGlue](https://github.com/cvg/LightGlue)。

---

## 演示

### 检测与 Zone 映射（GIF）

![检测与 Zone 映射演示](docs/assets/demo.gif)

### 单帧效果

<img src="docs/assets/demo_frame.png" width="640" alt="指板检测与 Zone 划分单帧截图">

### 关键点可视化

![关键点检测](experiments/output/kpt_debug.jpg)

---

## 实验结果摘要

以下数据来自[课程实验报告](docs/experiment_report.pdf)。复现需要原始数据、标注和训练权重。

数据集共 **811** 张图像（Train 568 / Val 162 / Test 81，比例 70% / 20% / 10%），使用 CVAT 标注 OBB，Pose 标注 24 个关键点（12 条品丝 × 2 端点）。

### YOLO 检测与关键点（训练 100 epoch，`imgsz=640`）

| 指标 | OBB 检测 | Pose 关键点 |
|------|----------|-------------|
| Precision | 99.97% | 79.40% |
| Recall | 100% | 77.67% |
| mAP@0.5 | 99.50% | 78.65% |
| mAP@0.5:0.95 | 96.79% | 24.20% |

### 端到端手部 → Zone 映射（Top-1 准确率）

| 方法 | Top-1 (%) | 平均 IoU | FPS |
|------|-----------|----------|-----|
| 经典 CV + 等分 Zone | 55.2 | 0.21 | 17.5 |
| 经典 CV + 品丝 Zone | 61.8 | 0.26 | 16.8 |
| **Pose + 等分 Zone** | 73.4 | 0.33 | 23.6 |
| **Pose + 品丝 Zone** | **78.9** | **0.39** | **25.1** |

### 消融实验

| 配置 | Top-1 (%) | 抖动率 ↓ | FPS |
|------|-----------|----------|-----|
| 完整方法 | 78.9 | — | 25.1 |
| w/o 透视矫正 | 69.7 | 12.6 | 26.3 |
| w/o CSRT 跟踪 | 77.1 | 8.9 | 18.4 |

**主要结论：**
- YOLO Pose 管线显著优于经典 Hough/LSD 方法（Top-1 提升约 17%）
- 基于品丝线段的 Zone 划分优于简单等分
- CSRT 时序跟踪可有效降低手部 ROI 抖动

---

## 项目结构

```
yolo-guitar/
├── play2tab/                  # 主程序
│   ├── gui/                   # PyQt6 可视化标注与演示界面
│   ├── video_processing/      # 检测、跟踪、Zone 映射、YOLO 模型封装
│   └── audio_processing/      # 音频旋律提取（librosa / basic_pitch）
├── experiments/               # Pose 检测与分区评估
├── scripts/
│   └── train_pose.py          # YOLO Pose 训练脚本
├── configs/
│   ├── data_pose.yaml         # Pose 数据集配置（24 关键点）
│   └── data_obb.yaml          # OBB 数据集配置
├── basic_pitch_torch/         # 音频转 MIDI（PyTorch 版 Basic Pitch）
├── lightglue/                 # 特征匹配跟踪（SuperPoint + LightGlue）
├── docs/
│   └── experiment_report.pdf  # 课程实验报告
├── requirements.txt
├── requirements-docker.txt
├── Dockerfile
└── README.md
```

### 核心模块

| 模块 | 文件 | 功能 |
|------|------|------|
| 经典检测 | `detector.py` | Canny 边缘 → LSD 直线 → RANSAC 品丝拟合 |
| 深度学习检测 | `two_stage_fretboard_modeler.py` | OBB 指板检测 → 裁剪旋正 → Pose 关键点 |
| 跨帧跟踪 | `tracker.py` | LightGlue 特征匹配 / CSRT ROI 跟踪 |
| Zone 生成 | `zone_detector.py` | 品丝线 → 12 个 Zone；手部 IoU 映射 |
| **几何矫正** | `utils/fret_geometry.py` | OBB 角点 refine + Homography + 十二平均律品丝约束 |
| 手部检测 | `detector.py` (HandDetector) | MediaPipe Hands + CSRT |
| GUI | `gui/gui.py` | 视频播放、标注、检测/跟踪演示 |

---

## 环境安装

推荐使用 Python 3.11 + Conda 虚拟环境。

```bash
conda create -n guitarplay2tab python=3.11.10
conda activate guitarplay2tab

pip install -r requirements.txt

# PyTorch（CUDA 12.4 示例）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 本地依赖包
pip install ./basic_pitch_torch
pip install ./lightglue
```

### 模型权重

Pose、OBB 和 Basic Pitch 权重需单独准备。GUI 优先读取项目根目录的 `last.pt`，也可以在使用 YOLO 功能时选择本地指板 Pose 权重。关键点须按品丝成对排列，坐标格式为 `(x, y)` 或 `(x, y, confidence)`。

经典检测与跟踪使用仓库内的指板模板。首次初始化 LightGlue 和 SuperPoint 时会下载上游权重。

### 数据集

将 YOLO 格式数据集放置于 `data/dataset/`：

```
data/dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

配置文件见 `configs/data_pose.yaml` 与 `configs/data_obb.yaml`。标注工具推荐使用 [CVAT](https://github.com/cvat-ai/cvat)（请单独安装，不包含在本仓库中）。

---

## 使用方法

### GUI 演示（推荐）

```bash
python play2tab/gui/gui.py
```

支持：指板检测/跟踪、YOLO 检测/跟踪、手部检测、Zone 可视化、标注导出。

### 音频转 MIDI

```bash
python play2tab/audio_processing/automatic_music_transcription.py guitar.wav \
    --weights path/to/basic_pitch.pth --output output/guitar.mid
```

### 训练 YOLO Pose 模型

```bash
python scripts/train_pose.py --data configs/data_pose.yaml --epochs 100 --batch 16 --device 0
```

使用 `--device cpu` 可在 CPU 上训练。传入 `--model path/to/last.pt` 可从本地 Pose 权重开始训练。省略 `--model` 时使用 Ultralytics 的 `yolo11n-pose.pt`。脚本会打印实际的训练输出目录。

### 运行实验评估

```bash
# 检查模型关键点定义
python experiments/check_model_keypoints.py --model last.pt --image path/to/image.jpg

# 测试关键点 → Zone 生成
python experiments/test_kpt_to_zones.py --model last.pt --image path/to/image.jpg

# 完整实验框架
python experiments/experiment_framework.py --model last.pt --data-dir path/to/images
```

详见 [`experiments/README.md`](experiments/README.md)。

---

## Docker 部署（Windows 11）

1. 安装 Docker Desktop（WSL2 后端）与 X Server（VcXsrv / Xming）
2. 构建镜像：

```bash
docker build -t guitarplay2tab .
```

3. 启动 X Server 后运行：

```bash
docker run --rm --gpus=all guitarplay2tab
```

> 首次构建会下载数 GB 依赖，耗时较长。修改 `requirements-docker.txt` 会使 Docker 缓存失效并重新安装依赖。

---

## 方法与创新点

### 与已有工作的区别

| 步骤 | Asmar 等（旋转裁剪） | 本文方法 |
|------|---------------------|----------|
| 指板定位 | Mask R-CNN 分割 mask | YOLO-OBB 检测 |
| 区域标准化 | 轮廓 → 最小外接矩形 → **平面旋转** | 四边形角点 → **Homography 透视矫正** |
| 品丝建模 | 线检测 + 后处理 | Pose 关键点 + **十二平均律约束** |
| 品格划分 | 相邻品丝间区域 | Zone\_i = between(F\_i, F\_{i+1}) |

旋转裁剪只能处理「斜矩形 → 水平矩形」；**Homography 可将透视梯形映射为标准俯视矩形**，更适合斜拍视频。

### YOLO 引导的单应性指板标准化

```text
YOLO-OBB 四角点 P
    ↓  边缘轮廓 refine（Canny + minAreaRect）
Homography: H = getPerspectiveTransform(P, Q)
    ↓  warpPerspective
标准矩形指板图 I_rect
    ↓
YOLO-Pose 24 关键点 → 十二平均律 refine → 12 Zone
```

经典 CV 管线则使用**消失点 Homography**（`detector.py` 中 `compute_homography`），在无需深度学习时同样完成透视矫正。

### 十二平均律品丝约束

相邻品丝间距满足：

\[
\frac{d_{n+1}}{d_n} = 2^{-1/12}
\]

在 `fret_geometry.py` 中，对 Pose 输出的品丝位置做比例校验、外推与插值，修正漏检/误检。消融实验表明，去掉透视矫正后 Top-1 从 **78.9%** 降至 **69.7%**。

---

## 技术路线

```
视频帧
  ├─ [经典 CV]  Canny → LSD → RANSAC → 品丝线 → 12 Zone
  │                    ↓
  │              LightGlue 跨帧跟踪
  │
  └─ [深度学习]  YOLO-OBB 指板 → 裁剪旋正 → YOLO-Pose 24 关键点 → 12 Zone
                              ↓
                    MediaPipe 手部检测 + CSRT 跟踪
                              ↓
                    IoU 映射：手部 BBox → Zone ID (0–11)
                              ↓
                    品位信息（为 Tab 生成提供输入）
```

Zone 定义：\( Z_i = \text{between}(F_i, F_{i+1}),\ i = 0, \ldots, 11 \)

手部映射：\( \text{IoU}(B_h, B_{z_i}) = \frac{|B_h \cap B_{z_i}|}{|B_h \cup B_{z_i}|} \)

---

## 已知问题

1. GUI 窗口拖动时可能导致跟踪失败（PyQt 相关）
2. 强反光、屏幕/Logo 遮挡、横按多品等场景下 Zone 映射准确率下降
3. Pose 模型 mAP@0.5:0.95 偏低（24.20%），关键点定位精度仍有提升空间

---

## 参考文献

1. Fischler & Bolles, RANSAC, CACM 1981
2. Lugaresi et al., MediaPipe, SysML 2019
3. Lukezic et al., CSRT Tracker, CVPR 2017
4. von Gioi et al., LSD Line Segment Detector, TPAMI 2010
5. Wiggins et al., Guitar Tablature Estimation, ISMIR 2019
6. Xi et al., GuitarSet Dataset, 2018
