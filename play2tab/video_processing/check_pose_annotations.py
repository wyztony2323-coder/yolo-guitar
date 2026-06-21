"""
标注质量检查脚本

快速检查Pose标注的质量：
1. 读取标注文件
2. 在图像上绘制24个关键点
3. 连接成12条品丝线段
4. 可视化检查标注是否正确
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional


def parse_pose_label(label_file: Path) -> Tuple[List[float], np.ndarray]:
    """
    解析Pose标注文件
    
    Args:
        label_file: 标注文件路径
    
    Returns:
        bbox: [cx, cy, w, h] 归一化边界框
        keypoints: (N, 3) 关键点 [x, y, visibility]
    """
    with open(label_file, 'r') as f:
        line = f.readline().strip()
        parts = line.split()
    
    if len(parts) < 5:
        raise ValueError(f"Invalid label format in {label_file}")
    
    # 解析边界框
    bbox = [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]
    
    # 计算关键点数量（剩余部分应该是 keypoints × 3）
    remaining = len(parts) - 5
    num_keypoints = remaining // 3
    
    if remaining % 3 != 0:
        raise ValueError(f"Invalid keypoint format in {label_file}: {remaining} values, not divisible by 3")
    
    # 解析关键点
    keypoints = []
    for i in range(num_keypoints):
        idx = 5 + i * 3
        x = float(parts[idx])
        y = float(parts[idx + 1])
        v = float(parts[idx + 2])
        keypoints.append([x, y, v])
    
    return bbox, np.array(keypoints)


def visualize_pose_annotation(image_path: Path, label_path: Path, output_path: Optional[Path] = None):
    """
    可视化Pose标注
    
    Args:
        image_path: 图像路径
        label_path: 标注文件路径
        output_path: 输出图像路径（可选）
    """
    # 读取图像
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Cannot read image {image_path}")
        return
    
    h, w = image.shape[:2]
    
    # 解析标注
    bbox, keypoints = parse_pose_label(label_path)
    
    # 转换关键点坐标到像素坐标
    kpts_pixel = keypoints[:, :2].copy()
    kpts_pixel[:, 0] *= w
    kpts_pixel[:, 1] *= h
    kpts_pixel = kpts_pixel.astype(int)
    
    # 绘制边界框
    cx, cy, bw, bh = bbox
    x1 = int((cx - bw/2) * w)
    y1 = int((cy - bh/2) * h)
    x2 = int((cx + bw/2) * w)
    y2 = int((cy + bh/2) * h)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # 绘制关键点
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
        (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128)
    ]
    
    for i in range(24):
        pt = tuple(kpts_pixel[i])
        v = int(keypoints[i, 2])
        
        # 根据可见性选择颜色
        if v == 2:  # 可见
            color = colors[i // 2]
            cv2.circle(image, pt, 5, color, -1)
        elif v == 1:  # 遮挡
            cv2.circle(image, pt, 5, (128, 128, 128), -1)
        else:  # 不可见
            cv2.circle(image, pt, 3, (64, 64, 64), 1)
        
        # 标注关键点编号
        cv2.putText(image, f"{i}", (pt[0] + 5, pt[1]), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
    
    # 绘制品丝线段（假设每2个点组成一条品丝）
    num_frets = len(keypoints) // 2
    for i in range(num_frets):
        if i * 2 + 1 < len(kpts_pixel):
            pt_a = tuple(kpts_pixel[i * 2])
            pt_b = tuple(kpts_pixel[i * 2 + 1])
            v_a = int(keypoints[i * 2, 2])
            v_b = int(keypoints[i * 2 + 1, 2])
            
            # 如果两个端点都可见或部分可见，绘制线段
            if v_a > 0 and v_b > 0:
                color = colors[i % len(colors)]
                cv2.line(image, pt_a, pt_b, color, 2)
                # 标注品丝编号
                mid_pt = ((pt_a[0] + pt_b[0]) // 2, (pt_a[1] + pt_b[1]) // 2)
                cv2.putText(image, f"F{i}", mid_pt,
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # 添加说明文字
    info_text = [
        f"Total keypoints: {len(keypoints)}",
        f"Visible: {np.sum(keypoints[:, 2] == 2)}",
        f"Occluded: {np.sum(keypoints[:, 2] == 1)}",
        f"Invisible: {np.sum(keypoints[:, 2] == 0)}"
    ]
    y_offset = 20
    for text in info_text:
        cv2.putText(image, text, (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
    
    # 保存或显示
    if output_path:
        cv2.imwrite(str(output_path), image)
        print(f"Visualization saved to: {output_path}")
    else:
        cv2.imshow("Pose Annotation Check", image)
        print("Press any key to continue...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def batch_check_annotations(dataset_dir: Path, num_samples: int = 10):
    """
    批量检查标注质量
    
    Args:
        dataset_dir: 数据集目录
        num_samples: 检查的样本数量
    """
    images_dir = dataset_dir / "images" / "train"
    labels_dir = dataset_dir / "labels_pose" / "train"
    output_dir = dataset_dir / "annotation_checks"
    output_dir.mkdir(exist_ok=True)
    
    # 获取所有图像文件
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    
    # 随机采样
    import random
    random.seed(42)
    sample_files = random.sample(image_files, min(num_samples, len(image_files)))
    
    print(f"Checking {len(sample_files)} annotations...")
    
    for img_file in sample_files:
        label_file = labels_dir / (img_file.stem + ".txt")
        
        if not label_file.exists():
            print(f"Warning: No label file for {img_file.name}")
            continue
        
        output_file = output_dir / f"check_{img_file.name}"
        visualize_pose_annotation(img_file, label_file, output_file)
        print(f"✓ Checked: {img_file.name}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python check_pose_annotations.py <dataset_dir> [num_samples]")
        print("Example: python check_pose_annotations.py ./dataset 10")
        sys.exit(1)
    
    dataset_dir = Path(sys.argv[1])
    num_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    batch_check_annotations(dataset_dir, num_samples)
