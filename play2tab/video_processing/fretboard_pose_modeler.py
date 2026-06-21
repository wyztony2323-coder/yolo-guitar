"""
基于YOLO Pose的品丝关键点检测和zone生成

两模型管线：
1. YOLOv8-OBB检测指板OBB
2. 裁剪+旋正指板区域
3. YOLOv8-Pose检测24个关键点（12条品丝）
4. 生成12个非均匀zone
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import os

from .fretboard import Fretboard
from .utils import utils_math as utils
from typing import Optional


class FretboardPoseModeler:
    """
    基于YOLO Pose的品丝关键点检测器
    
    功能：
    1. 在裁剪后的指板图像上检测24个关键点
    2. 重组为12条品丝线段
    3. 生成12个非均匀zone
    """
    
    def __init__(self, model_path: Optional[str] = None, num_frets: int = 12, num_strings: int = 6):
        """
        Args:
            model_path: YOLO Pose模型路径
            num_frets: 品位数量，默认12个
            num_strings: 琴弦数量，默认6根
        """
        self.num_frets = num_frets
        self.num_strings = num_strings
        self.yolo_model = None
        self.model_path = model_path
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """加载YOLO Pose模型"""
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO(model_path)
            self.model_path = model_path
            print(f"YOLO Pose model loaded from: {model_path}")
        except ImportError:
            raise ImportError("ultralytics not installed. Install with: pip install ultralytics")
        except Exception as e:
            raise Exception(f"Failed to load YOLO model: {e}")
    
    def detect_fret_keypoints(self, fretboard_image: np.ndarray) -> Optional[Dict]:
        """
        在裁剪后的指板图像上检测24个关键点
        
        Args:
            fretboard_image: 裁剪并旋正后的指板图像（BGR格式）
        
        Returns:
            pose_result: dict包含 {
                'keypoints': np.ndarray,        # (24, 2) 24个关键点坐标
                'keypoints_confidence': np.ndarray,  # (24,) 关键点置信度
                'bbox': [cx, cy, w, h],        # 水平边界框（归一化）
                'confidence': float,            # 检测置信度
                'fret_lines': np.ndarray        # (12, 2, 2) 12条品丝线段
            } 或 None
        """
        if self.yolo_model is None:
            raise ValueError("YOLO model not loaded. Call load_model() first.")
        
        # YOLO Pose预测
        results = self.yolo_model.predict(source=fretboard_image, show=False, save=False, verbose=False)
        
        if len(results) == 0 or results[0].keypoints is None or len(results[0].keypoints.data) == 0:
            return None
        
        result = results[0]
        
        # 获取关键点数据
        kpts_data = result.keypoints.data[0].cpu().numpy()  # shape: (24, 3) [x, y, visibility]
        
        if kpts_data.shape[0] < 24:
            print(f"Warning: Only {kpts_data.shape[0]} keypoints detected, expected 24")
            return None
        
        # 提取坐标和可见性
        keypoints = kpts_data[:24, :2].astype(int)  # (24, 2) 像素坐标
        keypoints_confidence = kpts_data[:24, 2]  # (24,) 可见性
        
        # 获取边界框（Pose模型输出的水平框）
        bbox_data = result.boxes.data[0].cpu().numpy()  # [x1, y1, x2, y2, conf, class]
        bbox = bbox_data[:4]  # [x1, y1, x2, y2]
        confidence = float(bbox_data[4])
        
        # 转换为cx cy w h格式（归一化）
        h, w = fretboard_image.shape[:2]
        cx = (bbox[0] + bbox[2]) / 2 / w
        cy = (bbox[1] + bbox[3]) / 2 / h
        bbox_w = (bbox[2] - bbox[0]) / w
        bbox_h = (bbox[3] - bbox[1]) / h
        
        # 重组为12条品丝线段
        # 每2个连续的点组成一条品丝：[端点A, 端点B]
        fret_lines = keypoints.reshape(12, 2, 2)  # (12, 2, 2)
        
        return {
            'keypoints': keypoints,  # (24, 2) 像素坐标
            'keypoints_confidence': keypoints_confidence,  # (24,)
            'bbox': [cx, cy, bbox_w, bbox_h],  # 归一化边界框
            'confidence': confidence,
            'fret_lines': fret_lines  # (12, 2, 2)
        }
    
    def generate_zones_from_fret_lines(self, fret_lines: np.ndarray, 
                                       image_shape: Tuple[int, int]) -> List[Dict]:
        """
        基于12条品丝线段生成12个非均匀zone
        
        核心方法：zone_i = between(fret_i, fret_{i+1})
        
        Args:
            fret_lines: 12条品丝线段，shape (12, 2, 2)
            image_shape: 图像尺寸 (height, width)
        
        Returns:
            zones: List[dict] 每个zone包含 {
                'id': int,
                'fret_id': int,
                'bbox': [x1, y1, x2, y2],
                'fret_range': (start, end),
                'fret_lines': List[np.ndarray],
                'string_zones': List[dict],
                'center': (x, y)
            }
        """
        zones = []
        h, w = image_shape[:2]
        
        # 按品丝位置排序
        fret_centers = fret_lines.mean(axis=1)  # (12, 2)
        x_range = fret_centers[:, 0].max() - fret_centers[:, 0].min()
        y_range = fret_centers[:, 1].max() - fret_centers[:, 1].min()
        
        if x_range > y_range:
            sort_key = fret_centers[:, 0]
            zone_dimension = 'x'
        else:
            sort_key = fret_centers[:, 1]
            zone_dimension = 'y'
        
        sorted_indices = np.argsort(sort_key)
        sorted_fret_lines = fret_lines[sorted_indices]
        sorted_fret_centers = fret_centers[sorted_indices]
        
        # 获取边界
        if zone_dimension == 'x':
            fret_positions = sorted_fret_centers[:, 0]
            x_min = 0
            x_max = w
            y_min = int(sorted_fret_centers[:, 1].min())
            y_max = int(sorted_fret_centers[:, 1].max())
        else:
            fret_positions = sorted_fret_centers[:, 1]
            x_min = int(sorted_fret_centers[:, 0].min())
            x_max = int(sorted_fret_centers[:, 0].max())
            y_min = 0
            y_max = h
        
        # 生成12个zone：zone_i = between(fret_i, fret_{i+1})
        for zone_id in range(self.num_frets):
            if zone_id == 0:
                left_boundary = x_min if zone_dimension == 'x' else y_min
                right_boundary = fret_positions[0]
            elif zone_id == self.num_frets - 1:
                left_boundary = fret_positions[zone_id - 1]
                right_boundary = x_max if zone_dimension == 'x' else y_max
            else:
                left_boundary = fret_positions[zone_id - 1]
                right_boundary = fret_positions[zone_id]
            
            # 计算zone边界框
            if zone_dimension == 'x':
                zone_x1 = int(left_boundary)
                zone_x2 = int(right_boundary)
                zone_y1 = y_min
                zone_y2 = y_max
            else:
                zone_x1 = x_min
                zone_x2 = x_max
                zone_y1 = int(left_boundary)
                zone_y2 = int(right_boundary)
            
            # 确保边界框在图像范围内
            zone_x1 = max(0, min(zone_x1, w))
            zone_x2 = max(0, min(zone_x2, w))
            zone_y1 = max(0, min(zone_y1, h))
            zone_y2 = max(0, min(zone_y2, h))
            
            # 获取边界品丝线段
            zone_fret_lines = []
            if zone_id > 0:
                zone_fret_lines.append(sorted_fret_lines[zone_id - 1])
            if zone_id < self.num_frets - 1:
                zone_fret_lines.append(sorted_fret_lines[zone_id])
            
            # 生成6根弦的区域
            string_zones = []
            if zone_dimension == 'x':
                string_height = (zone_y2 - zone_y1) / self.num_strings
                for string_id in range(self.num_strings):
                    string_y1 = int(zone_y1 + string_id * string_height)
                    string_y2 = int(zone_y1 + (string_id + 1) * string_height)
                    string_zones.append({
                        'id': string_id,
                        'string_name': ['E', 'A', 'D', 'G', 'B', 'e'][string_id] if string_id < 6 else f'String{string_id}',
                        'bbox': [zone_x1, string_y1, zone_x2, string_y2],
                        'center': ((zone_x1 + zone_x2) // 2, (string_y1 + string_y2) // 2)
                    })
            else:
                string_width = (zone_x2 - zone_x1) / self.num_strings
                for string_id in range(self.num_strings):
                    string_x1 = int(zone_x1 + string_id * string_width)
                    string_x2 = int(zone_x1 + (string_id + 1) * string_width)
                    string_zones.append({
                        'id': string_id,
                        'string_name': ['E', 'A', 'D', 'G', 'B', 'e'][string_id] if string_id < 6 else f'String{string_id}',
                        'bbox': [string_x1, zone_y1, string_x2, zone_y2],
                        'center': ((string_x1 + string_x2) // 2, (zone_y1 + zone_y2) // 2)
                    })
            
            zones.append({
                'id': zone_id,
                'fret_id': sorted_indices[zone_id] if zone_id < len(sorted_indices) else zone_id,
                'bbox': [zone_x1, zone_y1, zone_x2, zone_y2],
                'fret_range': (zone_id, zone_id + 1),
                'fret_lines': zone_fret_lines,
                'string_zones': string_zones,
                'center': ((zone_x1 + zone_x2) // 2, (zone_y1 + zone_y2) // 2)
            })
        
        return zones


def crop_and_rectify_fretboard(frame: np.ndarray, obb_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据OBB裁剪并旋正指板区域
    
    Args:
        frame: 原始图像
        obb_points: OBB的4个角点 (4, 2)
    
    Returns:
        rectified_image: 旋正后的指板图像
        transform_matrix: 变换矩阵（用于将关键点坐标映射回原图）
    """
    h, w = frame.shape[:2]
    
    # 计算OBB的宽度和高度
    width = int(np.linalg.norm(obb_points[1] - obb_points[0]))
    height = int(np.linalg.norm(obb_points[2] - obb_points[1]))
    
    # 定义目标矩形的4个角点（水平矩形）
    dst_points = np.array([
        [0, 0],
        [width, 0],
        [width, height],
        [0, height]
    ], dtype=np.float32)
    
    # 计算透视变换矩阵
    transform_matrix = cv2.getPerspectiveTransform(
        obb_points.astype(np.float32),
        dst_points
    )
    
    # 应用透视变换
    rectified_image = cv2.warpPerspective(frame, transform_matrix, (width, height))
    
    return rectified_image, transform_matrix
