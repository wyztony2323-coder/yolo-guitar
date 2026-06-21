"""
训练Pose模型（基于自动标注的数据）

使用自动生成的YOLO格式标签训练模型
"""

from ultralytics import YOLO
import argparse
from pathlib import Path


def train_pose_model(data_yaml: str, model_path: str = None, 
                    epochs: int = 100, imgsz: int = 640,
                    batch: int = 16, device = None,
                    project: str = "runs/pose", name: str = "fretboard_pose"):
    """
    训练Pose模型
    
    Args:
        data_yaml: 数据集YAML配置文件路径
        model_path: 预训练模型路径（如果None，使用yolo11n-pose.pt）
        epochs: 训练轮数
        imgsz: 图像尺寸
        batch: 批次大小
        device: 设备ID
        project: 项目目录
        name: 实验名称
    """
    print("=" * 60)
    print("训练Pose模型")
    print("=" * 60)
    
    # 检查数据配置文件
    data_yaml = Path(data_yaml)
    if not data_yaml.exists():
        print(f"❌ Data YAML not found: {data_yaml}")
        return
    
    print(f"\n📋 Data config: {data_yaml}")
    
    # 加载模型
    if model_path and Path(model_path).exists():
        print(f"📦 Loading pretrained model: {model_path}")
        model = YOLO(model_path)
    else:
        print(f"📦 Loading base model: yolo11n-pose.pt")
        model = YOLO("yolo11n-pose.pt")
    
    # 训练参数
    # 自动检测设备
    import torch
    if device is None:
        if torch.cuda.is_available():
            device = 0
            print(f"\n✅ CUDA available, using GPU")
        else:
            device = "cpu"
            print(f"\n⚠️  CUDA not available, using CPU")
            print(f"   Note: Training on CPU will be slower")
    elif isinstance(device, int):
        # 如果指定了GPU ID，检查CUDA是否可用
        if not torch.cuda.is_available():
            print(f"\n⚠️  CUDA not available, but device={device} was requested")
            print(f"   Automatically switching to CPU")
            device = "cpu"
        else:
            print(f"\n✅ Using GPU device {device}")
    
    print(f"\n⚙️  Training parameters:")
    print(f"   Epochs: {epochs}")
    print(f"   Image size: {imgsz}")
    print(f"   Batch size: {batch}")
    print(f"   Device: {device}")
    print(f"   Project: {project}")
    print(f"   Name: {name}")
    
    # 开始训练
    print(f"\n🚀 Starting training...")
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        # 优化参数
        lr0=0.01,
        lrf=0.1,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        # 数据增强
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
    )
    
    print(f"\n✅ Training complete!")
    print(f"📁 Results saved to: {project}/{name}")
    print(f"📁 Best model: {project}/{name}/weights/best.pt")
    print(f"📁 Last model: {project}/{name}/weights/last.pt")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Train Pose model")
    parser.add_argument("--data", type=str, default="configs/data_pose.yaml",
                       help="Data YAML file path")
    parser.add_argument("--model", type=str, default=None,
                       help="Pretrained model path (if None, use yolo11n-pose.pt)")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of epochs")
    parser.add_argument("--imgsz", type=int, default=640,
                       help="Image size")
    parser.add_argument("--batch", type=int, default=16,
                       help="Batch size")
    parser.add_argument("--device", type=str, default=None,
                       help="Device ID (0 for GPU, 'cpu' for CPU, None for auto-detect)")
    parser.add_argument("--project", type=str, default="runs/pose",
                       help="Project directory")
    parser.add_argument("--name", type=str, default="fretboard_pose",
                       help="Experiment name")
    
    args = parser.parse_args()
    
    # 处理device参数
    device = args.device
    if device is not None:
        if isinstance(device, str) and device.lower() == "cpu":
            device = "cpu"
        else:
            try:
                device = int(device)  # 尝试转换为整数（GPU ID）
            except (ValueError, TypeError):
                device = None  # 使用自动检测
    
    train_pose_model(
        args.data,
        args.model,
        args.epochs,
        args.imgsz,
        args.batch,
        device,
        args.project,
        args.name
    )


if __name__ == "__main__":
    main()
