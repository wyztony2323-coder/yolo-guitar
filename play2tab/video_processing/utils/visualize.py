import cv2
import numpy as np

from .utils_math import prepare_draw_frets, prepare_draw_strings

from typing import Union, List
from ..fretboard import Fretboard

def draw_houghline(image: cv2.typing.MatLike, line: Union[np.typing.NDArray, List], **kwargs) -> None:
    length = max(image.shape[0], image.shape[1])

    a = np.cos(line[1])
    b = np.sin(line[1])
    x0 = a * line[0]
    y0 = b * line[0]
    pt1 = (int(x0 + length*(-b)), int(y0 + length*(a)))
    pt2 = (int(x0 - length*(-b)), int(y0 - length*(a)))
    if 'thickness' in kwargs:
        thickness = kwargs['thickness']
    else:
        thickness = 1
    if 'color' in kwargs:
        color = kwargs['color']
    else:
        color = (0, 255, 0)
    cv2.line(image, pt1, pt2, color, thickness, cv2.LINE_AA)

def draw_houghline_batch(image: cv2.typing.MatLike, lines: np.typing.NDArray, **kwargs) -> None:
    length = max(image.shape[0], image.shape[1])

    a = np.cos(lines[:, 1])
    b = np.sin(lines[:, 1])
    x0 = a * lines[:, 0]
    y0 = b * lines[:, 0]
    if 'thickness' in kwargs:
        thickness = kwargs['thickness']
    else:
        thickness = 1
    if 'color' in kwargs:
        color = kwargs['color']
    else:
        color = (0, 255, 0)
    for i in range(lines.shape[0]):
        pt1 = (int(x0[i] + length*(-b[i])), int(y0[i] + length*(a[i])))
        pt2 = (int(x0[i] - length*(-b[i])), int(y0[i] - length*(a[i])))
        cv2.line(image, pt1, pt2, color, thickness, cv2.LINE_AA)

def draw_fretboard(image: cv2.typing.MatLike, fretboard: Fretboard) -> None:
    # 蓝白色调：指板边界框使用蓝色 (BGR: 235, 99, 37 = RGB: 37, 99, 235)
    cv2.drawContours(image, [np.intp(cv2.boxPoints(fretboard.oriented_bb))], 0, (235, 99, 37), 2)

    pnts1, pnts2 = prepare_draw_frets(fretboard.oriented_bb, fretboard.frets)
    for pt1, pt2 in zip(pnts1, pnts2):
        # 蓝白色调：品格线使用浅蓝色 (BGR: 250, 165, 96 = RGB: 96, 165, 250)
        cv2.line(image, pt1, pt2, color=(250, 165, 96), thickness=2)
    
    pnts1, pnts2 = prepare_draw_strings(fretboard.oriented_bb, fretboard.strings)
    # if pnts1.shape[0] == 2:
    #     pnts1 = pnts1[0, :] + (np.arange(0, 7)/6).reshape((7, 1)) @ (pnts1[1, :]-pnts1[0, :]).reshape((1, 2))
    #     pnts2 = pnts2[0, :] + (np.arange(0, 7)/6).reshape((7, 1)) @ (pnts2[1, :]-pnts2[0, :]).reshape((1, 2))
    #     pnts1 = pnts1.astype(int)
    #     pnts2 = pnts2.astype(int)
    for pt1, pt2 in zip(pnts1, pnts2):
        # 蓝白色调：弦线使用浅蓝色 (BGR: 250, 165, 96 = RGB: 96, 165, 250)
        cv2.line(image, pt1, pt2, color=(250, 165, 96), thickness=2)

def draw_hands(image, hands, draw_bbox=True, bbox_padding_ratio=0.1):
    """
    绘制手部关键点和bounding box
    
    Args:
        image: 要绘制的图像
        hands: numpy array, shape (num_hands, 21, 2) 手部关键点
        draw_bbox: 是否绘制bounding box
        bbox_padding_ratio: bounding box的padding比例
    """
    if hands is None or hands.shape[0] == 0:
        return
    
    connections = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [0, 5],
            [5, 6],
            [6, 7],
            [7, 8],
            [0, 9],
            [9, 10],
            [10, 11],
            [11, 12],
            [0, 13],
            [13, 14],
            [14, 15],
            [15, 16],
            [0, 17],
            [17, 18],
            [18, 19],
            [19, 20]
        ]
    # 蓝白色调：手部关键点连接线使用蓝色系渐变
    connection_color = [
        [37, 99, 235],   # 蓝色 - 拇指
        [37, 99, 235],
        [37, 99, 235],
        [37, 99, 235],
        [96, 165, 250],  # 浅蓝色 - 食指
        [96, 165, 250],
        [96, 165, 250],
        [96, 165, 250],
        [147, 197, 253], # 更浅的蓝色 - 中指
        [147, 197, 253],
        [147, 197, 253],
        [147, 197, 253],
        [191, 219, 254], # 很浅的蓝色 - 无名指
        [191, 219, 254],
        [191, 219, 254],
        [191, 219, 254],
        [219, 234, 254], # 极浅的蓝色 - 小指
        [219, 234, 254],
        [219, 234, 254],
        [219, 234, 254]
    ]
    for i in range(hands.shape[0]):
        # 绘制关键点和连接线
        for connection, color in zip(connections, connection_color):
            # BGR格式：将RGB转换为BGR
            cv2.line(image, hands[i][connection[0]], hands[i][connection[1]], (color[2], color[1], color[0]), 2)
        for landmark in hands[i]:
            # 蓝白色调：关键点使用蓝色 (BGR: 235, 99, 37 = RGB: 37, 99, 235)
            cv2.circle(image, (landmark[0], landmark[1]), 5, (235, 99, 37), 3)
        
        # 绘制bounding box
        if draw_bbox:
            # 计算bounding box
            x_coords = hands[i][:, 0]
            y_coords = hands[i][:, 1]
            x_min, x_max = int(x_coords.min()), int(x_coords.max())
            y_min, y_max = int(y_coords.min()), int(y_coords.max())
            
            # 添加padding
            width = x_max - x_min
            height = y_max - y_min
            padding_x = int(width * bbox_padding_ratio)
            padding_y = int(height * bbox_padding_ratio)
            
            # 确保坐标在图像范围内
            h, w = image.shape[:2]
            x1 = max(0, x_min - padding_x)
            y1 = max(0, y_min - padding_y)
            x2 = min(w - 1, x_max + padding_x)
            y2 = min(h - 1, y_max + padding_y)
            
            # 蓝白色调：手部bounding box使用蓝色 (BGR: 235, 99, 37 = RGB: 37, 99, 235)
            cv2.rectangle(image, (x1, y1), (x2, y2), (235, 99, 37), 2)
            
            # 可选：添加标签（蓝色文字）
            cv2.putText(image, "Hand", (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 99, 37), 1)

def dashed_vertical_line(img, x, y0, y1, color, stroke=5, gap=5):
    stride = stroke + gap
    for y in range(y0, y1):
        if (y % stride) < stroke:
            img[y,x] = color

def draw_houghlineP_batch(cdst, linesP):
    if linesP is not None:
        for i in range(0, len(linesP)):
            l = linesP[i][0].astype(int)
            cv2.line(cdst, (l[0], l[1]), (l[2], l[3]), (0,255,0), 1, cv2.LINE_AA)