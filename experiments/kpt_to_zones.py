"""
Step 2: 从关键点生成12个zone

实现稳定的几何划分：
1. 用关键点拟合指板四边形/OBB
2. 沿指板长轴方向等分12段
3. 输出12个zone polygon
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

try:
    from play2tab.video_processing.utils.fret_geometry import refine_fret_lines_with_12tet
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from play2tab.video_processing.utils.fret_geometry import refine_fret_lines_with_12tet


@dataclass
class Zone:
    """Zone数据结构"""
    id: int
    bbox: List[float]  # [x1, y1, x2, y2] 或 polygon
    polygon: np.ndarray  # (4, 2) 四个角点
    center: Tuple[float, float]
    fret_range: Tuple[int, int]  # (start_fret, end_fret)


class FretboardGeometryFitter:
    """
    从关键点拟合指板几何
    
    支持两种模式：
    1. 等分模式：沿长轴等分12段
    2. 品丝模式：使用关键点定义的品丝位置（如果K=24，对应12条品丝）
    """
    
    def __init__(self, num_frets: int = 12, num_strings: int = 6):
        self.num_frets = num_frets
        self.num_strings = num_strings
    
    def fit_fretboard_obb(self, keypoints: np.ndarray) -> Optional[np.ndarray]:
        """
        从关键点拟合指板OBB（4个角点）
        
        Args:
            keypoints: (K, 2) 或 (K, 3) 关键点坐标
        
        Returns:
            obb_points: (4, 2) OBB的4个角点，或None
        """
        if keypoints.shape[0] < 4:
            return None
        
        # 提取坐标（忽略可见性）
        kpts_xy = keypoints[:, :2] if keypoints.shape[1] >= 2 else keypoints
        
        # 方法1: 如果关键点包含指板四角，直接使用
        if keypoints.shape[0] >= 4:
            # 尝试找到边界点
            x_min_idx = np.argmin(kpts_xy[:, 0])
            x_max_idx = np.argmax(kpts_xy[:, 0])
            y_min_idx = np.argmin(kpts_xy[:, 1])
            y_max_idx = np.argmax(kpts_xy[:, 1])
            
            # 如果这些点足够分散，使用它们
            corners = np.array([
                kpts_xy[x_min_idx],  # 左
                kpts_xy[x_max_idx],  # 右
                kpts_xy[y_max_idx],  # 下
                kpts_xy[y_min_idx],  # 上
            ])
            
            # 转换为4个角点（左上、右上、右下、左下）
            # 简化：使用凸包
            from scipy.spatial import ConvexHull
            try:
                hull = ConvexHull(kpts_xy)
                hull_points = kpts_xy[hull.vertices]
                
                # 找到4个角点（最接近矩形的4个点）
                if len(hull_points) >= 4:
                    # 使用最小外接矩形
                    rect = cv2.minAreaRect(hull_points)
                    box = cv2.boxPoints(rect)
                    return box.astype(np.float32)
            except:
                pass
        
        # 方法2: 使用所有关键点的边界框
        x_min, y_min = kpts_xy.min(axis=0)
        x_max, y_max = kpts_xy.max(axis=0)
        
        # 创建矩形OBB（可以后续优化为旋转矩形）
        obb = np.array([
            [x_min, y_min],  # 左上
            [x_max, y_min],  # 右上
            [x_max, y_max],  # 右下
            [x_min, y_max],  # 左下
        ], dtype=np.float32)
        
        return obb
    
    def extract_fret_lines(self, keypoints: np.ndarray,
                           image_shape: Optional[Tuple[int, int]] = None,
                           apply_12tet: bool = True) -> Optional[np.ndarray]:
        """
        从关键点提取品丝线段
        
        假设：每2个连续点组成一条品丝
        
        Args:
            keypoints: (K, 2) 或 (K, 3) 关键点
            image_shape: (height, width)，用于十二平均律 refine
            apply_12tet: 是否应用十二平均律约束
        
        Returns:
            fret_lines: (num_frets, 2, 2) 品丝线段，或None
        """
        kpts_xy = keypoints[:, :2] if keypoints.shape[1] >= 2 else keypoints
        
        if kpts_xy.shape[0] % 2 == 0 and kpts_xy.shape[0] >= 2:
            # 偶数个点，假设每2个点一条品丝
            num_frets = kpts_xy.shape[0] // 2
            fret_lines = kpts_xy.reshape(num_frets, 2, 2)
            if apply_12tet and image_shape is not None:
                fret_lines = refine_fret_lines_with_12tet(
                    fret_lines, image_shape, num_frets=self.num_frets
                )
            return fret_lines
        
        return None
    
    def generate_zones_equal_division(self, obb_points: np.ndarray, 
                                      image_shape: Tuple[int, int]) -> List[Zone]:
        """
        方法1: 等分12段（工程近似，最稳）
        
        Args:
            obb_points: (4, 2) OBB的4个角点
            image_shape: (height, width)
        
        Returns:
            zones: List[Zone] 12个zone
        """
        h, w = image_shape[:2]
        
        # 计算OBB的主方向（长轴）
        # 使用两条长边确定方向
        edge1 = obb_points[1] - obb_points[0]
        edge2 = obb_points[2] - obb_points[1]
        
        # 选择较长的边作为主方向
        len1 = np.linalg.norm(edge1)
        len2 = np.linalg.norm(edge2)
        
        if len1 > len2:
            main_dir = edge1 / len1
            perp_dir = edge2 / len2
            long_edge_len = len1
            short_edge_len = len2
            start_point = obb_points[0]
        else:
            main_dir = edge2 / len2
            perp_dir = edge1 / len1
            long_edge_len = len2
            short_edge_len = len1
            start_point = obb_points[1]
        
        # 沿主方向等分12段
        zones = []
        segment_length = long_edge_len / self.num_frets
        
        for i in range(self.num_frets):
            # 计算当前段的起点和终点（沿主方向）
            start_offset = i * segment_length
            end_offset = (i + 1) * segment_length
            
            # 计算4个角点
            p1 = start_point + start_offset * main_dir
            p2 = start_point + end_offset * main_dir
            p3 = p2 + short_edge_len * perp_dir
            p4 = p1 + short_edge_len * perp_dir
            
            zone_polygon = np.array([p1, p2, p3, p4], dtype=np.float32)
            
            # 计算边界框
            x_coords = zone_polygon[:, 0]
            y_coords = zone_polygon[:, 1]
            bbox = [
                float(x_coords.min()),
                float(y_coords.min()),
                float(x_coords.max()),
                float(y_coords.max())
            ]
            
            # 计算中心点
            center = (float(x_coords.mean()), float(y_coords.mean()))
            
            zones.append(Zone(
                id=i,
                bbox=bbox,
                polygon=zone_polygon,
                center=center,
                fret_range=(i, i + 1)
            ))
        
        return zones
    
    def generate_zones_from_fret_lines(self, fret_lines: np.ndarray,
                                       image_shape: Tuple[int, int]) -> List[Zone]:
        """
        方法2: 使用品丝线段位置划分（更精确，但需要关键点定义清晰）
        
        Args:
            fret_lines: (N, 2, 2) N条品丝线段（N可以是12或更多，但只使用前12条）
            image_shape: (height, width)
        
        Returns:
            zones: List[Zone] 12个zone
        """
        # 只使用前12条品丝（如果超过12条）
        if len(fret_lines) > self.num_frets:
            fret_lines = fret_lines[:self.num_frets]
        h, w = image_shape[:2]
        
        # 计算每条品丝的中心位置（用于排序）
        fret_centers = fret_lines.mean(axis=1)  # (12, 2)
        
        # 确定主方向（x或y）
        x_range = fret_centers[:, 0].max() - fret_centers[:, 0].min()
        y_range = fret_centers[:, 1].max() - fret_centers[:, 1].min()
        
        if x_range > y_range:
            # 横向指板
            sort_key = fret_centers[:, 0]
            zone_dimension = 'x'
            # 计算上下边界（使用品丝线段的端点）
            y_min = fret_lines[:, :, 1].min()
            y_max = fret_lines[:, :, 1].max()
        else:
            # 纵向指板
            sort_key = fret_centers[:, 1]
            zone_dimension = 'y'
            # 计算左右边界
            x_min = fret_lines[:, :, 0].min()
            x_max = fret_lines[:, :, 0].max()
        
        # 按主方向排序
        sorted_indices = np.argsort(sort_key)
        sorted_fret_centers = fret_centers[sorted_indices]
        sorted_fret_lines = fret_lines[sorted_indices]
        
        # 获取边界
        if zone_dimension == 'x':
            fret_positions = sorted_fret_centers[:, 0]
            x_min = max(0, fret_lines[:, :, 0].min())
            x_max = min(w, fret_lines[:, :, 0].max())
            y_min = max(0, fret_lines[:, :, 1].min())
            y_max = min(h, fret_lines[:, :, 1].max())
        else:
            fret_positions = sorted_fret_centers[:, 1]
            x_min = max(0, fret_lines[:, :, 0].min())
            x_max = min(w, fret_lines[:, :, 0].max())
            y_min = max(0, fret_lines[:, :, 1].min())
            y_max = min(h, fret_lines[:, :, 1].max())
        
        # 生成12个zone：zone_i = between(fret_i, fret_{i+1})
        zones = []
        
        for zone_id in range(self.num_frets):
            if zone_id == 0:
                # 第一个zone：从图像边界到第一条品丝
                left_boundary = x_min if zone_dimension == 'x' else y_min
                right_boundary = fret_positions[0]
            elif zone_id == self.num_frets - 1:
                # 最后一个zone：从最后一条品丝到图像边界
                left_boundary = fret_positions[zone_id - 1]
                right_boundary = x_max if zone_dimension == 'x' else y_max
            else:
                # 中间zone：两条品丝之间
                left_boundary = fret_positions[zone_id - 1]
                right_boundary = fret_positions[zone_id]
            
            # 计算zone边界框
            if zone_dimension == 'x':
                zone_x1 = int(left_boundary)
                zone_x2 = int(right_boundary)
                zone_y1 = int(y_min)
                zone_y2 = int(y_max)
            else:
                zone_x1 = int(x_min)
                zone_x2 = int(x_max)
                zone_y1 = int(left_boundary)
                zone_y2 = int(right_boundary)
            
            # 确保在图像范围内
            zone_x1 = max(0, min(zone_x1, w))
            zone_x2 = max(0, min(zone_x2, w))
            zone_y1 = max(0, min(zone_y1, h))
            zone_y2 = max(0, min(zone_y2, h))
            
            # 创建zone polygon
            zone_polygon = np.array([
                [zone_x1, zone_y1],  # 左上
                [zone_x2, zone_y1],  # 右上
                [zone_x2, zone_y2],  # 右下
                [zone_x1, zone_y2],  # 左下
            ], dtype=np.float32)
            
            bbox = [float(zone_x1), float(zone_y1), float(zone_x2), float(zone_y2)]
            center = (float((zone_x1 + zone_x2) / 2), float((zone_y1 + zone_y2) / 2))
            
            zones.append(Zone(
                id=zone_id,
                bbox=bbox,
                polygon=zone_polygon,
                center=center,
                fret_range=(zone_id, zone_id + 1)
            ))
        
        return zones
    
    def generate_zones(self, keypoints: np.ndarray, 
                     image_shape: Tuple[int, int],
                     method: str = "auto") -> List[Zone]:
        """
        生成12个zone（主入口）
        
        Args:
            keypoints: (K, 2) 或 (K, 3) 关键点
            image_shape: (height, width)
            method: "auto", "equal", "fret_lines"
        
        Returns:
            zones: List[Zone] 12个zone
        """
        if method == "auto":
            # 自动选择方法
            # 如果关键点数量是偶数且>=4，尝试使用品丝线段方法
            if keypoints.shape[0] % 2 == 0 and keypoints.shape[0] >= 4:
                fret_lines = self.extract_fret_lines(
                    keypoints, image_shape, apply_12tet=True
                )
                if fret_lines is not None and len(fret_lines) > 0:
                    # 如果品丝数量>=12，使用品丝线段方法
                    # 如果<12，仍然使用等分方法（因为我们只需要12个zone）
                    if len(fret_lines) >= 12:
                        # 只使用前12条品丝
                        fret_lines = fret_lines[:12]
                        return self.generate_zones_from_fret_lines(fret_lines, image_shape)
            
            # 否则使用等分方法
            method = "equal"
        
        if method == "equal":
            # 等分方法
            obb_points = self.fit_fretboard_obb(keypoints)
            if obb_points is None:
                return []
            return self.generate_zones_equal_division(obb_points, image_shape)
        
        elif method == "fret_lines":
            # 品丝线段方法
            fret_lines = self.extract_fret_lines(
                keypoints, image_shape, apply_12tet=True
            )
            if fret_lines is None:
                # 回退到等分方法
                obb_points = self.fit_fretboard_obb(keypoints)
                if obb_points is None:
                    return []
                return self.generate_zones_equal_division(obb_points, image_shape)
            return self.generate_zones_from_fret_lines(fret_lines, image_shape)
        
        return []


def visualize_zones(image: np.ndarray, zones: List[Zone], 
                   keypoints: Optional[np.ndarray] = None) -> np.ndarray:
    """
    可视化zones和关键点
    
    Args:
        image: 输入图像
        zones: List[Zone]
        keypoints: 可选，关键点
    
    Returns:
        vis_image: 可视化图像
    """
    vis_img = image.copy()
    
    # 定义颜色
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 0), (0, 128, 0), (0, 0, 128),
        (128, 128, 0), (128, 0, 128), (0, 128, 128),
    ]
    
    # 绘制zones
    for zone in zones:
        color = colors[zone.id % len(colors)]
        
        # 绘制polygon
        pts = zone.polygon.astype(int)
        cv2.polylines(vis_img, [pts], True, color, 2)
        
        # 标注zone ID
        cx, cy = int(zone.center[0]), int(zone.center[1])
        cv2.putText(vis_img, f"Z{zone.id}", (cx-10, cy),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # 绘制关键点（如果提供）
    if keypoints is not None:
        kpts_xy = keypoints[:, :2] if keypoints.shape[1] >= 2 else keypoints
        for i, kpt in enumerate(kpts_xy):
            x, y = int(kpt[0]), int(kpt[1])
            cv2.circle(vis_img, (x, y), 3, (0, 255, 255), -1)
            cv2.putText(vis_img, str(i), (x+4, y-4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
    
    return vis_img
