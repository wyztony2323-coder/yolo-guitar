"""
TapToTab方法集成：Zone-based指板和手部建模

基于论文方法：
1. 将指板分割为fret zones（品位区域）
2. 检测手部bounding box
3. 使用IoU计算手部与zone的重叠关系，确定按的品位
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional, Union
from .fretboard import Fretboard
from .utils import utils_math as utils


def calculate_iou(bbox1: List[float], bbox2: List[float]) -> float:
    """
    计算两个bounding box的IoU (Intersection over Union)
    
    Args:
        bbox1: [x1, y1, x2, y2] 格式的边界框
        bbox2: [x1, y1, x2, y2] 格式的边界框
    
    Returns:
        iou: float [0, 1]，IoU分数
    """
    # 计算交集区域
    x1_inter = max(bbox1[0], bbox2[0])
    y1_inter = max(bbox1[1], bbox2[1])
    x2_inter = min(bbox1[2], bbox2[2])
    y2_inter = min(bbox1[3], bbox2[3])
    
    # 如果没有交集
    if x2_inter <= x1_inter or y2_inter <= y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    
    # 计算两个bbox的面积
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union_area = area1 + area2 - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


class HandBBoxGenerator:
    """从手部关键点生成bounding box"""
    
    def __init__(self, padding_ratio: float = 0.1):
        """
        Args:
            padding_ratio: 边界框的padding比例（相对于bbox尺寸）
        """
        self.padding_ratio = padding_ratio
    
    def mediapipe_to_bbox(self, hand_landmarks) -> List[float]:
        """
        从MediaPipe手部关键点生成bounding box（归一化坐标）
        
        Args:
            hand_landmarks: MediaPipe手部关键点对象
        
        Returns:
            bbox: [x1, y1, x2, y2] 归一化坐标 [0, 1]
        """
        # 提取所有关键点的x, y坐标
        x_coords = [lm.x for lm in hand_landmarks.landmark]
        y_coords = [lm.y for lm in hand_landmarks.landmark]
        
        # 计算边界
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        # 添加padding
        width = x_max - x_min
        height = y_max - y_min
        padding_x = width * self.padding_ratio
        padding_y = height * self.padding_ratio
        
        return [
            max(0.0, x_min - padding_x),
            max(0.0, y_min - padding_y),
            min(1.0, x_max + padding_x),
            min(1.0, y_max + padding_y)
        ]
    
    def numpy_to_bbox(self, hand_keypoints: np.ndarray, image_shape: Tuple[int, int]) -> List[int]:
        """
        从numpy格式的关键点生成bounding box（像素坐标）
        
        Args:
            hand_keypoints: numpy array shape (21, 2) 或 (21, 3)，像素坐标
            image_shape: (height, width) 图像尺寸
        
        Returns:
            bbox: [x1, y1, x2, y2] 像素坐标
        """
        if hand_keypoints.shape[0] == 0:
            return None
        
        if hand_keypoints.shape[1] >= 2:
            x_coords = hand_keypoints[:, 0]
            y_coords = hand_keypoints[:, 1]
        else:
            raise ValueError("Hand keypoints must have at least x, y coordinates")
        
        x_min, x_max = float(x_coords.min()), float(x_coords.max())
        y_min, y_max = float(y_coords.min()), float(y_coords.max())
        
        # 添加padding
        width = x_max - x_min
        height = y_max - y_min
        padding_x = width * self.padding_ratio
        padding_y = height * self.padding_ratio
        
        h, w = image_shape[:2]
        return [
            max(0, int(x_min - padding_x)),
            max(0, int(y_min - padding_y)),
            min(w, int(x_max + padding_x)),
            min(h, int(y_max + padding_y))
        ]


class FretZoneGenerator:
    """基于检测到的品丝生成fret zones"""
    
    def __init__(self, num_zones: int = 12):
        """
        Args:
            num_zones: zone数量，默认12个（对应12个品位）
        """
        self.num_zones = num_zones
    
    def generate_zones_from_frets(self, fretboard: Fretboard, image_shape: Tuple[int, int]) -> List[Dict]:
        """
        从检测到的品丝生成fret zones
        
        方法：基于品丝位置，将指板区域划分为多个zone
        
        Args:
            fretboard: 检测到的指板对象（包含frets和strings）
            image_shape: 图像尺寸 (height, width)
        
        Returns:
            zones: List[dict] 每个zone包含 {
                'id': int,                    # zone ID (0-based)
                'fret_id': int,               # 对应的品位编号
                'bbox': [x1, y1, x2, y2],     # zone的边界框（像素坐标）
                'fret_range': (start, end),   # 覆盖的品位范围
                'center': (x, y)               # zone中心点
            }
        """
        zones = []
        
        if fretboard.frets is None or len(fretboard.frets) == 0:
            return zones
        
        # 获取指板的边界框
        oriented_bb = fretboard.oriented_bb
        box_points = cv2.boxPoints(oriented_bb).astype(int)
        
        # 获取品丝位置（在图像坐标系中）
        frets = fretboard.frets  # shape: (n_frets, 2) [r, theta]
        strings = fretboard.strings  # shape: (2, 2) [r, theta]
        
        # 计算每根品丝与指板边界的交点
        h, w = image_shape[:2]
        
        # 获取指板区域的边界
        x_min = int(box_points[:, 0].min())
        x_max = int(box_points[:, 0].max())
        y_min = int(box_points[:, 1].min())
        y_max = int(box_points[:, 1].max())
        
        # 按品丝位置排序（从低品位到高品位）
        # 假设品丝的r值越大，品位越高（需要根据实际情况调整）
        sorted_indices = np.argsort(frets[:, 0])
        sorted_frets = frets[sorted_indices]
        
        num_frets = len(sorted_frets)
        
        # 如果品丝数量少于zone数量，每个zone对应一个品位
        # 如果品丝数量多于zone数量，多个品丝合并到一个zone
        frets_per_zone = max(1, num_frets // self.num_zones)
        
        for zone_id in range(self.num_zones):
            start_fret_idx = zone_id * frets_per_zone
            end_fret_idx = min((zone_id + 1) * frets_per_zone, num_frets)
            
            if start_fret_idx >= num_frets:
                break
            
            # 计算zone的边界
            # 使用品丝线与指板边界的交点来确定zone区域
            zone_bbox = self._calculate_zone_bbox(
                sorted_frets[start_fret_idx:end_fret_idx],
                strings,
                (x_min, y_min, x_max, y_max),
                image_shape
            )
            
            if zone_bbox is not None:
                # Calculate fret number (reversed: Zone 0 = Fret 12, Zone 11 = Fret 1)
                fret_num = self.num_zones - zone_id  # Zone 0 -> Fret 12, Zone 11 -> Fret 1
                zones.append({
                    'id': zone_id,
                    'fret_id': sorted_indices[start_fret_idx] if start_fret_idx < num_frets else -1,
                    'fret_num': fret_num,  # 1-based fret number (reversed)
                    'bbox': zone_bbox,
                    'fret_range': (start_fret_idx, end_fret_idx),
                    'center': (
                        (zone_bbox[0] + zone_bbox[2]) // 2,
                        (zone_bbox[1] + zone_bbox[3]) // 2
                    )
                })
        
        return zones
    
    def _calculate_zone_bbox(self, frets: np.ndarray, strings: np.ndarray, 
                             fretboard_bounds: Tuple[int, int, int, int],
                             image_shape: Tuple[int, int]) -> Optional[List[int]]:
        """
        计算zone的边界框
        
        Args:
            frets: 该zone包含的品丝
            strings: 琴弦线
            fretboard_bounds: (x_min, y_min, x_max, y_max) 指板边界
            image_shape: 图像尺寸
        
        Returns:
            bbox: [x1, y1, x2, y2] 或 None
        """
        x_min, y_min, x_max, y_max = fretboard_bounds
        h, w = image_shape[:2]
        
        # 简化方法：使用指板边界和品丝位置估算zone区域
        # 更精确的方法需要计算品丝线与指板边界的交点
        
        if len(frets) == 0:
            return None
        
        # 计算zone在指板中的相对位置
        # 这里使用简化方法，实际应该基于品丝线的几何关系
        
        # 估算zone的宽度（基于品丝数量）
        zone_width = (x_max - x_min) / self.num_zones
        
        # zone的x范围
        zone_x1 = x_min + (frets[0, 0] / frets[:, 0].max()) * (x_max - x_min) - zone_width / 2
        zone_x2 = zone_x1 + zone_width
        
        # zone的y范围（使用指板的y范围）
        zone_y1 = y_min
        zone_y2 = y_max
        
        return [
            max(0, int(zone_x1)),
            max(0, int(zone_y1)),
            min(w, int(zone_x2)),
            min(h, int(zone_y2))
        ]
    
    def generate_zones_by_formula(self, fretboard: Fretboard, num_zones: int = 2) -> List[Dict]:
        """
        使用TapToTab公式生成zones: ZONE = f / (max_frets/num_zones)
        
        这是论文中Experiment #4的方法，将类别数压缩到2类：
        - Left Hand Position Segment 1
        - Fretboard (其他区域)
        
        Args:
            fretboard: 指板对象
            num_zones: zone数量（默认2个）
        
        Returns:
            zones: List[dict]
        """
        zones = []
        
        if fretboard.frets is None or len(fretboard.frets) == 0:
            return zones
        
        num_frets = len(fretboard.frets)
        max_frets = num_frets
        
        # 使用公式计算每个品位属于哪个zone
        # ZONE = f / (max_frets/num_zones)
        frets_per_zone = max_frets / num_zones
        
        # 获取指板边界
        oriented_bb = fretboard.oriented_bb
        box_points = cv2.boxPoints(oriented_bb).astype(int)
        x_min = int(box_points[:, 0].min())
        x_max = int(box_points[:, 0].max())
        y_min = int(box_points[:, 1].min())
        y_max = int(box_points[:, 1].max())
        
        # Determine fret direction: check if frets are ordered from low to high or high to low
        # For guitar fretboard: typically low frets (1-3) are near nut (left), high frets (10-12) are near body (right)
        # But in images, the orientation might be reversed depending on camera angle
        # We'll reverse the mapping: Zone 0 (leftmost) = Fret 12, Zone 11 (rightmost) = Fret 1
        
        for zone_id in range(num_zones):
            # 计算该zone覆盖的品位范围
            start_fret = int(zone_id * frets_per_zone)
            end_fret = int((zone_id + 1) * frets_per_zone)
            
            # 计算zone的边界框
            zone_width = (x_max - x_min) / num_zones
            zone_x1 = x_min + zone_id * zone_width
            zone_x2 = zone_x1 + zone_width
            
            # Calculate actual fret number (1-based, from 1 to 12)
            # REVERSED: Zone 0 (leftmost) = Fret 12, Zone 1 = Fret 11, ..., Zone 11 (rightmost) = Fret 1
            # This assumes low frets are on the right side of the image (near body)
            actual_fret_num = num_zones - zone_id  # Zone 0 -> Fret 12, Zone 11 -> Fret 1
            
            zones.append({
                'id': zone_id,
                'fret_id': actual_fret_num - 1,  # 0-based fret index
                'fret_num': actual_fret_num,  # 1-based fret number
                'fret_range': (start_fret, end_fret),
                'bbox': [int(zone_x1), y_min, int(zone_x2), y_max],
                'center': (
                    int((zone_x1 + zone_x2) / 2),
                    int((y_min + y_max) / 2)
                )
            })
        
        return zones


def map_hand_to_fret_zone(hand_bbox: List[int], fret_zones: List[Dict], 
                          iou_threshold: float = 0.1) -> Tuple[Optional[Dict], float]:
    """
    将手部bounding box映射到最匹配的fret zone
    
    Args:
        hand_bbox: [x1, y1, x2, y2] 手部边界框（像素坐标）
        fret_zones: List[dict] zone列表，每个包含'bbox'键
        iou_threshold: IoU阈值，低于此值认为没有匹配
    
    Returns:
        best_zone: dict 最佳匹配的zone，或None如果没有匹配
        iou_score: float 最佳IoU分数
    """
    if hand_bbox is None or len(fret_zones) == 0:
        return None, 0.0
    
    best_zone = None
    best_iou = 0.0
    
    for zone in fret_zones:
        zone_bbox = zone['bbox']
        iou = calculate_iou(hand_bbox, zone_bbox)
        
        if iou > best_iou:
            best_iou = iou
            best_zone = zone
    
    # 如果IoU太低，认为没有匹配
    if best_iou < iou_threshold:
        return None, best_iou
    
    return best_zone, best_iou


def visualize_zones_and_hand(frame: np.ndarray, zones: List[Dict], 
                             hand_bbox: Optional[List[int]] = None,
                             mapped_zone: Optional[Dict] = None) -> np.ndarray:
    """
    可视化fret zones和手部bounding box
    
    Args:
        frame: 输入图像
        zones: zone列表
        hand_bbox: 手部边界框
        mapped_zone: 映射到的zone
    
    Returns:
        vis_frame: 可视化后的图像
    """
    vis_frame = frame.copy()
    
    # 绘制所有zones
    for zone in zones:
        bbox = zone['bbox']
        color = (0, 255, 0) if mapped_zone and zone['id'] == mapped_zone['id'] else (255, 0, 0)
        thickness = 3 if mapped_zone and zone['id'] == mapped_zone['id'] else 1
        
        cv2.rectangle(vis_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, thickness)
        
        # 添加zone ID标签
        cv2.putText(vis_frame, f"Zone {zone['id']}", 
                   (bbox[0], bbox[1] - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # 绘制手部bounding box
    if hand_bbox is not None:
        cv2.rectangle(vis_frame, 
                     (hand_bbox[0], hand_bbox[1]), 
                     (hand_bbox[2], hand_bbox[3]), 
                     (0, 0, 255), 2)
        cv2.putText(vis_frame, "Hand", 
                   (hand_bbox[0], hand_bbox[1] - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    return vis_frame
