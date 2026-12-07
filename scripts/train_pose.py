"""Train a YOLO Pose model on annotated guitar fretboards."""

import argparse
from pathlib import Path


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "configs" / "data_pose.yaml"
DEFAULT_WEIGHTS = "yolo11n-pose.pt"


def train_pose_model(
    data_yaml: str | Path,
    model_path: str | None = None,
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str | int | None = None,
    project: str = "runs/pose",
    name: str = "fretboard_pose",
):
    """Train a Pose checkpoint and return the Ultralytics metrics."""
    data_path = Path(data_yaml).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML does not exist: {data_path}")

    weights = DEFAULT_WEIGHTS
    if model_path is not None:
        weights_path = Path(model_path).expanduser().resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {weights_path}")
        weights = str(weights_path)

    from ultralytics import YOLO

    model = YOLO(weights)
    if model.task != "pose":
        raise ValueError(f"Expected a Pose checkpoint, got task {model.task!r}: {weights}")

    results = model.train(
        data=str(data_path),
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


    print(f"Run directory: {model.trainer.save_dir}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Train a guitar fretboard Pose model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Dataset YAML")
    parser.add_argument("--model", help=f"Local Pose checkpoint, defaults to {DEFAULT_WEIGHTS}")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", help="Ultralytics device, e.g. cpu, 0, or 0,1")
    parser.add_argument("--project", default="runs/pose")
    parser.add_argument("--name", default="fretboard_pose")
    args = parser.parse_args()
    options = vars(args)
    data = options.pop("data")
    weights = options.pop("model")
    try:
        train_pose_model(data, model_path=weights, **options)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
