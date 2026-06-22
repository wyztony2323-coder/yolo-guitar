"""
指板几何工具：OBB 角点 refine、Homography 矫正、十二平均律品丝约束。
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import List, Optional, Tuple

# 相邻品丝间距比：2^(-1/12)
FRET_SPACING_RATIO = 2 ** (-1 / 12)


def order_obb_points(pts: np.ndarray) -> np.ndarray:
    """将 4 个角点排序为：左上、右上、右下、左下。"""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    order = np.argsort(angles)
    ordered = pts[order]

    # 使 index 0 为左上（y 最小的一侧里 x 较小者）
    top_two = ordered[np.argsort(ordered[:, 1])[:2]]
    top_two = top_two[np.argsort(top_two[:, 0])]
    start_idx = None
    for i, p in enumerate(ordered):
        if np.allclose(p, top_two[0]):
            start_idx = i
            break
    if start_idx is None:
        return ordered
    return np.roll(ordered, -start_idx, axis=0)


def refine_obb_corners_from_edges(
    frame: np.ndarray,
    obb_points: np.ndarray,
    padding: int = 12,
) -> np.ndarray:
    """
    在 OBB 区域内用边缘轮廓 refine 四边形角点。
    比直接使用网络 OBB 四角更能适应透视梯形。
    """
    obb_points = order_obb_points(obb_points)
    h, w = frame.shape[:2]

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, obb_points.astype(np.int32), 255)

    x_min = max(0, int(obb_points[:, 0].min()) - padding)
    x_max = min(w, int(obb_points[:, 0].max()) + padding)
    y_min = max(0, int(obb_points[:, 1].min()) - padding)
    y_max = min(h, int(obb_points[:, 1].max()) + padding)

    crop = frame[y_min:y_max, x_min:x_max]
    crop_mask = mask[y_min:y_max, x_min:x_max]
    if crop.size == 0:
        return obb_points

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_and(gray, crop_mask)
    edges = cv2.Canny(gray, 30, 100)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return obb_points

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 200:
        return obb_points

    rect = cv2.minAreaRect(largest)
    refined = cv2.boxPoints(rect).astype(np.float32)
    refined[:, 0] += x_min
    refined[:, 1] += y_min
    return order_obb_points(refined)


def crop_and_rectify_fretboard(
    frame: np.ndarray,
    obb_points: np.ndarray,
    refine: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    YOLO-OBB 引导的单应性透视矫正。

    P (原图四边形) -> Q (标准矩形)，I_rect = warpPerspective(I, H)
    """
    obb_points = np.asarray(obb_points, dtype=np.float32).reshape(4, 2)
    if refine:
        obb_points = refine_obb_corners_from_edges(frame, obb_points)
    else:
        obb_points = order_obb_points(obb_points)

    width = int(max(np.linalg.norm(obb_points[1] - obb_points[0]),
                    np.linalg.norm(obb_points[2] - obb_points[3])))
    height = int(max(np.linalg.norm(obb_points[2] - obb_points[1]),
                     np.linalg.norm(obb_points[3] - obb_points[0])))
    width = max(width, 32)
    height = max(height, 32)

    dst_points = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]],
        dtype=np.float32,
    )
    transform_matrix = cv2.getPerspectiveTransform(obb_points, dst_points)
    rectified_image = cv2.warpPerspective(
        frame, transform_matrix, (width, height), flags=cv2.INTER_LINEAR
    )
    return rectified_image, transform_matrix


def _ratio_in_tolerance(ratio: float, tol: float) -> bool:
    target = FRET_SPACING_RATIO
    return target - tol <= ratio <= target + tol


def refine_fret_positions_12tet(
    positions: np.ndarray,
    num_frets: int = 12,
    ratio_tol: float = 0.2,
) -> np.ndarray:
    """
    用十二平均律间距约束 refine 品丝中心位置。

    在检测到的不完整品丝序列上，找最长连续符合 2^(-1/12) 比例的子序列，
    再向外扩展/插值得到 num_frets 条品丝位置。
    """
    positions = np.sort(np.asarray(positions, dtype=np.float64))
    if len(positions) == 0:
        return np.linspace(0, 1, num_frets)

    if len(positions) == 1:
        span = max(positions[0], 1.0)
        return np.linspace(0, span, num_frets)

    spacings = np.diff(positions)
    if len(spacings) == 0:
        return positions

    ratios = spacings[1:] / np.maximum(spacings[:-1], 1e-6)

    best_start, best_len = 0, 1
    cur_start, cur_len = 0, 1
    for i, ratio in enumerate(ratios):
        if _ratio_in_tolerance(ratio, ratio_tol):
            cur_len += 1
        else:
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
            cur_start, cur_len = i + 1, 1
    if cur_len > best_len:
        best_start, best_len = cur_start, cur_len

    anchor = positions[best_start: best_start + best_len + 1]
    if len(anchor) < 2:
        anchor = positions
        if len(anchor) < 2:
            lo, hi = positions[0], positions[-1]
            return np.linspace(lo, hi, num_frets)

    # 以锚点序列向两侧按理论间距扩展
    refined = list(anchor)
    c = FRET_SPACING_RATIO

    while len(refined) < num_frets and refined[0] > 0:
        refined.insert(0, refined[0] - c * (refined[1] - refined[0]))

    while len(refined) < num_frets:
        refined.append(refined[-1] + c * (refined[-1] - refined[-2]))

    refined = np.array(refined[:num_frets], dtype=np.float64)

    # 若检测点更多，用最小二乘缩放对齐
    if len(positions) >= 3:
        detected = positions
        scale = (detected[-1] - detected[0]) / max(refined[-1] - refined[0], 1e-6)
        offset = detected[0] - refined[0] * scale
        refined = refined * scale + offset

    return refined


def refine_fret_lines_with_12tet(
    fret_lines: np.ndarray,
    image_shape: Tuple[int, int],
    num_frets: int = 12,
    ratio_tol: float = 0.2,
) -> np.ndarray:
    """
    对 Pose 输出的品丝线段应用十二平均律约束，修正端点位置。

    Args:
        fret_lines: (N, 2, 2) 每条品丝两个端点
        image_shape: (height, width)

    Returns:
        refined_lines: (num_frets, 2, 2)
    """
    fret_lines = np.asarray(fret_lines, dtype=np.float32).reshape(-1, 2, 2)
    if len(fret_lines) == 0:
        return fret_lines

    h, w = image_shape[:2]
    centers = fret_lines.mean(axis=1)
    x_range = centers[:, 0].max() - centers[:, 0].min()
    y_range = centers[:, 1].max() - centers[:, 1].min()

    if x_range >= y_range:
        axis = 0
        span_min, span_max = 0.0, float(w)
        perp_vals = centers[:, 1]
    else:
        axis = 1
        span_min, span_max = 0.0, float(h)
        perp_vals = centers[:, 0]

    positions = centers[:, axis]
    refined_positions = refine_fret_positions_12tet(
        positions, num_frets=num_frets, ratio_tol=ratio_tol
    )
    refined_positions = np.clip(refined_positions, span_min, span_max)

    perp_center = float(np.median(perp_vals))
    perp_half = max(20.0, float(np.ptp(perp_vals)) / 2 + 10)

    refined_lines = np.zeros((num_frets, 2, 2), dtype=np.float32)
    for i, pos in enumerate(refined_positions):
        if axis == 0:
            refined_lines[i] = [
                [pos, perp_center - perp_half],
                [pos, perp_center + perp_half],
            ]
        else:
            refined_lines[i] = [
                [perp_center - perp_half, pos],
                [perp_center + perp_half, pos],
            ]

    return refined_lines


def refine_keypoints_with_12tet(
    keypoints: np.ndarray,
    image_shape: Tuple[int, int],
    num_frets: int = 12,
) -> np.ndarray:
    """将 (2*num_frets, 2/3) 关键点按十二平均律 refine。"""
    kpts = np.asarray(keypoints, dtype=np.float32)
    if kpts.shape[0] < 2:
        return kpts

    fret_lines = kpts.reshape(-1, 2, kpts.shape[1])[:, :, :2]
    if fret_lines.shape[0] > num_frets:
        fret_lines = fret_lines[:num_frets]
    refined = refine_fret_lines_with_12tet(fret_lines, image_shape, num_frets=num_frets)
    out = refined.reshape(-1, 2)
    if kpts.shape[1] >= 3:
        vis = np.ones((out.shape[0], 1), dtype=np.float32) * 2
        return np.hstack([out, vis])
    return out
