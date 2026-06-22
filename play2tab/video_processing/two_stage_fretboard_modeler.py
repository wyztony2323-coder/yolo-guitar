"""
两阶段指板建模系统

管线：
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
from .yolo_obb_fretboard_modeler import YOLOOBBFretboardModeler
from .fretboard_pose_modeler import FretboardPoseModeler
from .utils.fret_geometry import crop_and_rectify_fretboard


class TwoStageFretboardModeler:
    """
    两阶段指板建模器
    
    阶段1：OBB检测指板区域
    阶段2：Pose检测品丝关键点
    """
    
    def __init__(self, obb_model_path: str, pose_model_path: str, 
                 num_frets: int = 12, num_strings: int = 6):
        """
        Args:
            obb_model_path: YOLO OBB模型路径
            pose_model_path: YOLO Pose模型路径
            num_frets: 品位数量
            num_strings: 琴弦数量
        """
        self.num_frets = num_frets
        self.num_strings = num_strings
        
        # 初始化OBB检测器
        self.obb_modeler = YOLOOBBFretboardModeler(
            model_path=obb_model_path,
            num_frets=num_frets,
            num_strings=num_strings
        )
        
        # 初始化Pose检测器
        self.pose_modeler = FretboardPoseModeler(
            model_path=pose_model_path,
            num_frets=num_frets,
            num_strings=num_strings
        )
    
    def detect_and_model(self, frame: np.ndarray) -> Optional[Dict]:
        """
        完整的两阶段检测和建模流程
        
        Args:
            frame: 输入图像 (BGR格式)
        
        Returns:
            result: dict包含 {
                'obb_result': dict,        # OBB检测结果
                'rectified_image': np.ndarray,  # 旋正后的指板图像
                'pose_result': dict,       # Pose检测结果
                'zones': List[dict],       # 12个zone
                'fretboard': Fretboard     # Fretboard对象（兼容现有代码）
            } 或 None
        """
        # 阶段1：OBB检测
        obb_result = self.obb_modeler.detect_fretboard_obb_only(frame)
        if obb_result is None:
            return None
        
        # 阶段2：OBB 引导 Homography 透视矫正
        rectified_image, transform_matrix = crop_and_rectify_fretboard(
            frame,
            obb_result['obb'],
            refine=True,
        )
        
        # 阶段3：Pose检测（在旋正后的图像上）
        pose_result = self.pose_modeler.detect_fret_keypoints(rectified_image)
        if pose_result is None:
            return None
        
        # 阶段4：生成zone（在旋正后的图像坐标系中）
        zones = self.pose_modeler.generate_zones_from_fret_lines(
            pose_result['fret_lines'],
            rectified_image.shape[:2]
        )
        
        # 将关键点坐标映射回原图坐标系（如果需要）
        # 使用transform_matrix的逆矩阵
        inv_transform = np.linalg.inv(transform_matrix)
        
        # 转换fret_lines到原图坐标系
        fret_lines_original = []
        for fret_line in pose_result['fret_lines']:
            # 将两个端点转换回原图坐标
            pts_homogeneous = np.hstack([
                fret_line,
                np.ones((2, 1))
            ])
            pts_transformed = (inv_transform @ pts_homogeneous.T).T[:, :2]
            fret_lines_original.append(pts_transformed)
        fret_lines_original = np.array(fret_lines_original)
        
        # 创建Fretboard对象（兼容现有代码）
        fretboard = self._create_fretboard_from_results(
            obb_result, 
            fret_lines_original, 
            frame.shape[:2]
        )
        
        return {
            'obb_result': obb_result,
            'rectified_image': rectified_image,
            'pose_result': pose_result,
            'zones': zones,
            'fretboard': fretboard,
            'transform_matrix': transform_matrix,
            'fret_lines_original': fret_lines_original
        }
    
    def _create_fretboard_from_results(self, obb_result: Dict, 
                                      fret_lines: np.ndarray,
                                      image_shape: Tuple[int, int]) -> Fretboard:
        """
        从检测结果创建Fretboard对象（兼容现有代码）
        """
        # 将品丝线段转换为Hough线格式
        from .utils import utils_math as utils
        
        # 简化：使用OBB创建Fretboard
        # 实际应用中，可以根据fret_lines更精确地计算
        oriented_bb = cv2.minAreaRect(obb_result['obb'])
        
        # 生成简化的品丝和琴弦（实际应该基于fret_lines）
        # 这里使用占位符，实际应该从fret_lines计算
        h, w = image_shape[:2]
        center = obb_result['center']
        
        # 生成品丝（简化方法）
        num_detected_frets = len(fret_lines) if fret_lines is not None else self.num_frets
        frets = []
        for i in range(num_detected_frets):
            # 使用Hough线格式 [r, theta]
            # 这里需要根据fret_lines计算实际的r和theta
            r = center[1] + (i - num_detected_frets/2) * 20
            theta = np.pi / 2
            frets.append([r, theta])
        
        # 生成琴弦（简化方法）
        strings = []
        for i in range(2):  # 只需要上下两根弦
            r = center[0] + (i - 0.5) * 100
            theta = 0
            strings.append([r, theta])
        
        return Fretboard(
            np.array(frets),
            np.array(strings),
            oriented_bb
        )
    
    def visualize_results(self, frame: np.ndarray, result: Dict) -> np.ndarray:
        """
        可视化两阶段检测结果
        
        Args:
            frame: 原始图像
            result: detect_and_model返回的结果
        
        Returns:
            vis_frame: 可视化后的图像
        """
        vis_frame = frame.copy()
        
        # 绘制OBB
        obb_result = result['obb_result']
        obb_points = obb_result['obb']
        cv2.polylines(vis_frame, [obb_points], True, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"OBB ({obb_result['confidence']:.2f})",
                    (obb_points[0][0], obb_points[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 绘制品丝线段（在原图坐标系中）
        if 'fret_lines_original' in result:
            fret_lines = result['fret_lines_original']
            for i, fret_line in enumerate(fret_lines):
                pt1 = tuple(fret_line[0].astype(int))
                pt2 = tuple(fret_line[1].astype(int))
                cv2.line(vis_frame, pt1, pt2, (0, 255, 255), 2)
                mid_pt = ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2)
                cv2.putText(vis_frame, f"F{i}", mid_pt,
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        
        # 绘制zones（在原图坐标系中，需要转换）
        # 这里简化处理，实际应该转换zone的bbox坐标
        zones = result.get('zones', [])
        for zone in zones:
            # 注意：zones是在rectified_image坐标系中，需要转换
            # 这里简化显示，实际应该做坐标转换
            pass
        
        return vis_frame


def create_visualization_comparison(original_frame: np.ndarray, 
                                   rectified_image: np.ndarray,
                                   pose_result: Dict) -> np.ndarray:
    """
    创建对比可视化：原图 vs 旋正后的指板图 + 关键点
    
    Args:
        original_frame: 原始图像
        rectified_image: 旋正后的指板图像
        pose_result: Pose检测结果
    
    Returns:
        comparison: 对比图像
    """
    h1, w1 = original_frame.shape[:2]
    h2, w2 = rectified_image.shape[:2]
    
    # 创建对比画布
    comparison = np.zeros((max(h1, h2), w1 + w2 + 20, 3), dtype=np.uint8)
    
    # 左侧：原图
    comparison[:h1, :w1] = original_frame
    
    # 右侧：旋正后的图像 + 关键点
    vis_rectified = rectified_image.copy()
    
    # 绘制关键点
    if pose_result.get('keypoints') is not None:
        keypoints = pose_result['keypoints']
        for i in range(24):
            pt = tuple(keypoints[i].astype(int))
            v = int(pose_result['keypoints_confidence'][i])
            if v == 2:
                cv2.circle(vis_rectified, pt, 5, (0, 255, 0), -1)
            elif v == 1:
                cv2.circle(vis_rectified, pt, 5, (128, 128, 128), -1)
            cv2.putText(vis_rectified, f"{i}", (pt[0] + 5, pt[1]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        # 绘制品丝线段
        if pose_result.get('fret_lines') is not None:
            fret_lines = pose_result['fret_lines']
            for i, fret_line in enumerate(fret_lines):
                pt1 = tuple(fret_line[0].astype(int))
                pt2 = tuple(fret_line[1].astype(int))
                cv2.line(vis_rectified, pt1, pt2, (0, 255, 255), 2)
                mid_pt = ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2)
                cv2.putText(vis_rectified, f"F{i}", mid_pt,
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    
    comparison[:h2, w1 + 20:] = vis_rectified
    
    # 添加标签
    cv2.putText(comparison, "Original", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(comparison, "Rectified + Keypoints", (w1 + 30, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return comparison
