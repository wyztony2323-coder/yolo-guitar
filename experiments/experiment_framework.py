"""
实验框架：Round A/B/C

Round A: Pose评估（关键点精度）
Round B: Zone评估（几何划分稳定性）
Round C: 下游任务（可选）
"""

import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import json
from tqdm import tqdm

from ultralytics import YOLO
from kpt_to_zones import FretboardGeometryFitter, Zone


@dataclass
class ExperimentConfig:
    """实验配置"""
    model_path: str
    data_dir: str
    output_dir: str
    imgsz: int = 640
    batch_size: int = 16
    device: int = 0


@dataclass
class PoseMetrics:
    """Pose评估指标"""
    num_keypoints: int
    visible_keypoints: int
    avg_keypoint_error: float  # 如果有GT
    oks_map: Optional[float] = None


@dataclass
class ZoneMetrics:
    """Zone评估指标"""
    num_zones: int
    zone_areas: List[float]
    zone_boundary_stability: float  # 相邻帧边界抖动
    zone_iou: Optional[float] = None  # 如果有GT


class ExperimentFramework:
    """实验框架主类"""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.model = YOLO(config.model_path)
        self.fitter = FretboardGeometryFitter(num_frets=12, num_strings=6)
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def round_a_evaluate_pose(self, image_paths: List[str], 
                              gt_keypoints: Optional[Dict[str, np.ndarray]] = None) -> Dict:
        """
        Round A: 评估Pose（关键点精度）
        
        Args:
            image_paths: 测试图像路径列表
            gt_keypoints: 可选，GT关键点 {image_name: keypoints}
        
        Returns:
            metrics: 评估指标
        """
        print("=" * 60)
        print("Round A: Pose Evaluation")
        print("=" * 60)
        
        all_keypoints = []
        all_errors = []
        
        for img_path in tqdm(image_paths, desc="Evaluating pose"):
            # 预测
            results = self.model.predict(
                img_path, 
                imgsz=self.config.imgsz,
                verbose=False
            )
            
            if len(results) == 0 or results[0].keypoints is None:
                continue
            
            kpts = results[0].keypoints.data[0].cpu().numpy()
            all_keypoints.append(kpts)
            
            # 如果有GT，计算误差
            if gt_keypoints:
                img_name = Path(img_path).name
                if img_name in gt_keypoints:
                    gt_kpts = gt_keypoints[img_name]
                    # 计算平均像素误差
                    if kpts.shape == gt_kpts.shape:
                        error = np.mean(np.linalg.norm(
                            kpts[:, :2] - gt_kpts[:, :2], axis=1
                        ))
                        all_errors.append(error)
        
        # 计算指标
        metrics = {
            'num_images': len(image_paths),
            'num_detections': len(all_keypoints),
            'avg_keypoints_per_image': np.mean([k.shape[0] for k in all_keypoints]) if all_keypoints else 0,
            'avg_keypoint_error': np.mean(all_errors) if all_errors else None,
        }
        
        print(f"\n📊 Results:")
        print(f"   Images processed: {metrics['num_images']}")
        print(f"   Detections: {metrics['num_detections']}")
        print(f"   Avg keypoints: {metrics['avg_keypoints_per_image']:.1f}")
        if metrics['avg_keypoint_error']:
            print(f"   Avg error: {metrics['avg_keypoint_error']:.2f} pixels")
        
        return metrics
    
    def round_b_evaluate_zones(self, image_paths: List[str],
                               method: str = "auto") -> Dict:
        """
        Round B: 评估Zone（几何划分稳定性）
        
        Args:
            image_paths: 测试图像路径列表
            method: "auto", "equal", "fret_lines"
        
        Returns:
            metrics: 评估指标
        """
        print("\n" + "=" * 60)
        print("Round B: Zone Evaluation")
        print("=" * 60)
        
        all_zones = []
        zone_areas_list = []
        
        for img_path in tqdm(image_paths, desc="Evaluating zones"):
            # 读取图像
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            h, w = img.shape[:2]
            
            # 预测关键点
            results = self.model.predict(
                img_path,
                imgsz=self.config.imgsz,
                verbose=False
            )
            
            if len(results) == 0 or results[0].keypoints is None:
                continue
            
            kpts = results[0].keypoints.data[0].cpu().numpy()
            
            # 生成zones
            zones = self.fitter.generate_zones(kpts, (h, w), method=method)
            
            if len(zones) > 0:
                all_zones.append(zones)
                # 计算每个zone的面积
                areas = []
                for zone in zones:
                    # 使用polygon面积
                    area = cv2.contourArea(zone.polygon.astype(np.int32))
                    areas.append(area)
                zone_areas_list.append(areas)
        
        # 计算指标
        if zone_areas_list:
            avg_areas = np.mean(zone_areas_list, axis=0)
            area_std = np.std(zone_areas_list, axis=0)
        else:
            avg_areas = []
            area_std = []
        
        metrics = {
            'num_images': len(image_paths),
            'num_successful': len(all_zones),
            'avg_zones_per_image': len(all_zones[0]) if all_zones else 0,
            'zone_areas_mean': avg_areas.tolist() if len(avg_areas) > 0 else [],
            'zone_areas_std': area_std.tolist() if len(area_std) > 0 else [],
        }
        
        print(f"\n📊 Results:")
        print(f"   Images processed: {metrics['num_images']}")
        print(f"   Successful: {metrics['num_successful']}")
        print(f"   Avg zones per image: {metrics['avg_zones_per_image']}")
        if metrics['zone_areas_mean']:
            print(f"   Zone area range: {min(metrics['zone_areas_mean']):.0f} - {max(metrics['zone_areas_mean']):.0f} pixels²")
        
        return metrics
    
    def round_b_evaluate_stability(self, video_path: str, 
                                  method: str = "auto") -> Dict:
        """
        Round B扩展: 评估相邻帧zone边界稳定性
        
        Args:
            video_path: 视频路径
            method: zone生成方法
        
        Returns:
            metrics: 稳定性指标
        """
        print("\n" + "=" * 60)
        print("Round B Extension: Zone Boundary Stability")
        print("=" * 60)
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"❌ Cannot open video: {video_path}")
            return {}
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Video: {video_path}")
        print(f"   FPS: {fps:.2f}, Frames: {total_frames}")
        
        prev_zones = None
        boundary_displacements = []
        
        frame_count = 0
        sample_interval = max(1, int(fps / 2))  # 每0.5秒采样一帧
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % sample_interval != 0:
                frame_count += 1
                continue
            
            h, w = frame.shape[:2]
            
            # 预测关键点
            results = self.model.predict(
                frame,
                imgsz=self.config.imgsz,
                verbose=False
            )
            
            if len(results) == 0 or results[0].keypoints is None:
                frame_count += 1
                continue
            
            kpts = results[0].keypoints.data[0].cpu().numpy()
            
            # 生成zones
            zones = self.fitter.generate_zones(kpts, (h, w), method=method)
            
            if len(zones) == 0:
                frame_count += 1
                continue
            
            # 计算边界位移（与上一帧比较）
            if prev_zones is not None and len(prev_zones) == len(zones):
                # 计算每个zone边界的平均位移
                displacements = []
                for i, (prev_zone, curr_zone) in enumerate(zip(prev_zones, zones)):
                    # 计算中心点位移
                    prev_center = np.array(prev_zone.center)
                    curr_center = np.array(curr_zone.center)
                    displacement = np.linalg.norm(curr_center - prev_center)
                    displacements.append(displacement)
                
                if displacements:
                    boundary_displacements.append(np.mean(displacements))
            
            prev_zones = zones
            frame_count += 1
        
        cap.release()
        
        # 计算稳定性指标
        if boundary_displacements:
            avg_displacement = np.mean(boundary_displacements)
            std_displacement = np.std(boundary_displacements)
        else:
            avg_displacement = 0
            std_displacement = 0
        
        metrics = {
            'num_frames_processed': frame_count,
            'num_comparisons': len(boundary_displacements),
            'avg_boundary_displacement': float(avg_displacement),
            'std_boundary_displacement': float(std_displacement),
        }
        
        print(f"\n📊 Results:")
        print(f"   Frames processed: {metrics['num_frames_processed']}")
        print(f"   Comparisons: {metrics['num_comparisons']}")
        print(f"   Avg boundary displacement: {metrics['avg_boundary_displacement']:.2f} pixels")
        print(f"   Std displacement: {metrics['std_boundary_displacement']:.2f} pixels")
        
        return metrics
    
    def run_experiment(self, test_images: List[str], 
                      video_path: Optional[str] = None,
                      gt_keypoints: Optional[Dict] = None):
        """
        运行完整实验
        
        Args:
            test_images: 测试图像路径列表
            video_path: 可选，用于稳定性评估的视频
            gt_keypoints: 可选，GT关键点
        """
        print("\n" + "=" * 60)
        print("Running Full Experiment")
        print("=" * 60)
        
        results = {}
        
        # Round A: Pose评估
        results['round_a'] = self.round_a_evaluate_pose(test_images, gt_keypoints)
        
        # Round B: Zone评估
        results['round_b_zones'] = self.round_b_evaluate_zones(test_images, method="auto")
        
        # Round B扩展: 稳定性评估（如果有视频）
        if video_path:
            results['round_b_stability'] = self.round_b_evaluate_stability(video_path, method="auto")
        
        # 保存结果
        results_file = self.output_dir / "experiment_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Results saved to: {results_file}")
        
        return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Run experiment framework")
    parser.add_argument("--model", type=str, default="last.pt", help="Model path")
    parser.add_argument("--data-dir", type=str, required=True, help="Test data directory")
    parser.add_argument("--output", type=str, default="experiments/results", help="Output directory")
    parser.add_argument("--video", type=str, help="Optional video for stability test")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    
    args = parser.parse_args()
    
    # 收集测试图像
    data_dir = Path(args.data_dir)
    test_images = list(data_dir.glob("*.jpg")) + list(data_dir.glob("*.png"))
    test_images = [str(img) for img in test_images[:50]]  # 限制数量
    
    if len(test_images) == 0:
        print(f"❌ No images found in {args.data_dir}")
        return
    
    print(f"📸 Found {len(test_images)} test images")
    
    # 创建配置
    config = ExperimentConfig(
        model_path=args.model,
        data_dir=args.data_dir,
        output_dir=args.output,
        imgsz=args.imgsz
    )
    
    # 运行实验
    framework = ExperimentFramework(config)
    framework.run_experiment(
        test_images,
        video_path=args.video,
        gt_keypoints=None  # 如果有GT，在这里提供
    )


if __name__ == "__main__":
    main()
