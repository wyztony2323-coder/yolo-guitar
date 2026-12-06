# Pose 与品位分区评估

在仓库根目录运行以下命令。准备指板 Pose 权重和待评估的图片，按需提供连续视频。先核实关键点数量、顺序和坐标格式，再检查生成的品位分区。

## 检查关键点

```bash
python experiments/check_model_keypoints.py \
    --model last.pt --image sample.jpg --output kpt_debug.jpg
```

输出包含模型任务类型、关键点形状和编号可视化。对于来源不同的权重，以实际标注定义为准。

## 对比分区方法

```bash
python experiments/test_kpt_to_zones.py \
    --model last.pt --image sample.jpg --output experiments/results
```

脚本保存关键点编号与分区可视化。可以在同一张图上比较等分和基于品丝线段的边界。

## 批量评估

```bash
python experiments/experiment_framework.py \
    --model last.pt --data-dir path/to/images --output experiments/results
```

结果写入 `experiment_results.json`，包含关键点检测数、分区生成成功数和面积统计。加上 `--video path/to/video.mp4` 可测量相邻帧的边界位移。课程实验的指标和配置见[实验报告](../docs/experiment_report.pdf)。
