# 实验框架使用指南

按照研究路径设计的实验框架，用于验证 `last.pt` 模型和 zone 生成。

---

## 📋 实验路线

### Round A: Pose评估（关键点精度）
- A0: 直接用 `last.pt` 推理（zero-shot）
- A1: 用少量新数据微调
- A2: 从通用pose backbone重新训练

### Round B: Zone评估（几何划分稳定性）
- 评估12个zone的生成准确性
- 评估相邻帧zone边界稳定性

### Round C: 下游任务（可选）
- 左手位置检测 + zone匹配

---

## 🚀 快速开始

### Step 1: 检查模型关键点定义

```bash
# 检查模型基本信息
python experiments/check_model_keypoints.py \
    --model last.pt \
    --image path/to/test_image.jpg \
    --output kpt_debug.jpg
```

**输出**：
- 模型task、kpt_shape信息
- 关键点可视化图像（带编号）
- 关键点统计信息

**确认信息**：
1. 关键点数量（K = ?）
2. 关键点格式（(K,3) 或 (K,2)）
3. 关键点语义顺序（点0对应什么？）

---

### Step 2: 测试 kpt → 12 zones

```bash
# 测试zone生成
python experiments/test_kpt_to_zones.py \
    --model last.pt \
    --image path/to/test_image.jpg \
    --output experiments/output
```

**输出**：
- `zones_equal_*.jpg`: 等分方法生成的zones
- `zones_fret_*.jpg`: 品丝线段方法生成的zones（如果K=24）
- `keypoints_*.jpg`: 关键点编号可视化

**确认**：
- zone划分是否合理
- 两种方法哪个更好

---

### Step 3: 运行完整实验

```bash
# Round A + Round B
python experiments/experiment_framework.py \
    --model last.pt \
    --data-dir path/to/test_images \
    --output experiments/results \
    --video path/to/test_video.mp4  # 可选，用于稳定性测试
```

**输出**：
- `experiment_results.json`: 评估指标
- 控制台输出详细结果

---

## 📊 实验指标

### Round A: Pose指标
- `num_detections`: 成功检测数量
- `avg_keypoints_per_image`: 平均关键点数量
- `avg_keypoint_error`: 平均像素误差（如果有GT）

### Round B: Zone指标
- `num_successful`: 成功生成zone的图像数
- `zone_areas_mean`: 各zone的平均面积
- `zone_areas_std`: 各zone面积的方差
- `avg_boundary_displacement`: 相邻帧边界平均位移（稳定性）

---

## 🔧 微调训练（Round A1）

如果zero-shot效果不够好，可以微调：

```python
from ultralytics import YOLO

model = YOLO("last.pt")
model.train(
    data="configs/data_pose.yaml",
    imgsz=640,
    epochs=30,
    batch=16,
    lr0=1e-3,  # 小学习率微调
    lrf=1e-2,
    warmup_epochs=2,
    cos_lr=True,
    patience=20,
    device=0,
    project="runs/pose",
    name="fretboard_pose_ft",
)
```

---

## 📝 实验记录

建议记录：

1. **模型信息**：
   - `last.pt` 的 kpt_shape
   - 关键点语义顺序

2. **Round A结果**：
   - A0 (zero-shot) 的指标
   - A1 (finetune) 的指标（如果做了）
   - 对比分析

3. **Round B结果**：
   - Zone生成成功率
   - Zone边界稳定性
   - 两种方法（equal vs fret_lines）对比

4. **消融实验**：
   - 输入分辨率影响（640 vs 960）
   - 数据域影响（近景 vs 远景）
   - 几何后处理方法影响

---

## 🎯 下一步

根据实验结果：

1. **如果关键点精度不够**：
   - 收集更多标注数据
   - 微调模型（Round A1）
   - 尝试不同backbone（Round A2）

2. **如果zone划分不稳定**：
   - 优化几何拟合算法
   - 使用品丝线段方法（如果K=24）
   - 添加平滑约束

3. **如果整体效果可接受**：
   - 集成到主流程
   - 进行下游任务测试（Round C）

---

## 📚 相关文件

- `check_model_keypoints.py`: 模型关键点检查
- `kpt_to_zones.py`: Zone生成模块
- `test_kpt_to_zones.py`: Zone生成测试
- `experiment_framework.py`: 完整实验框架
