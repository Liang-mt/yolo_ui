# -*- coding: utf-8 -*-
"""
YOLOv5 OpenCV DNN 推理模块
独立于 UI，只负责模型加载、预处理、推理、后处理和画框。
"""
import cv2
import numpy as np

# ---------------- 配置 ----------------
WEIGHTS = "./weights/best.onnx"
INPUT_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.45
CLASS_NAMES = ['car', 'person', 'motorcycle', 'bicycle']
# 每个类别的画框颜色 (BGR)
CLASS_COLORS = [
    (0, 0, 255),     # car        - 红
    (0, 255, 0),     # person     - 绿
    (255, 0, 0),     # motorcycle - 蓝
    (0, 255, 255),   # bicycle    - 黄
]


def letterbox(img, new_shape=640, color=(114, 114, 114)):
    """等比缩放 + 灰色 padding，返回 (img, scale_ratio, (pad_x, pad_y))"""
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape - new_w) / 2, (new_shape - new_h) / 2
    if (w, h) != (new_w, new_h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def postprocess(out, r, pad, orig_shape, conf_thres=CONF_THRES, iou_thres=IOU_THRES):
    """
    将 YOLOv5 ONNX 输出 (25200, 5+nc) 转换为检测框列表。
    返回: [(x1, y1, x2, y2, conf, cls_id), ...]
    """
    boxes, scores, class_ids = [], [], []
    pad_x, pad_y = pad
    orig_h, orig_w = orig_shape
    for det in out:
        obj = det[4]
        if obj < conf_thres:
            continue
        cls_scores = det[5:]
        cls_id = int(np.argmax(cls_scores))
        conf = float(obj * cls_scores[cls_id])
        if conf < conf_thres:
            continue
        cx, cy, w, h = det[0], det[1], det[2], det[3]
        # letterbox 坐标 → 原图坐标
        x1 = (cx - w / 2 - pad_x) / r
        y1 = (cy - h / 2 - pad_y) / r
        x2 = (cx + w / 2 - pad_x) / r
        y2 = (cy + h / 2 - pad_y) / r
        # 裁剪到原图范围
        x1 = max(0, min(x1, orig_w))
        y1 = max(0, min(y1, orig_h))
        x2 = max(0, min(x2, orig_w))
        y2 = max(0, min(y2, orig_h))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(conf)
        class_ids.append(cls_id)

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thres, iou_thres)
    results = []
    for i in indices:
        x, y, w, h = boxes[i]
        results.append((int(x), int(y), int(x + w), int(y + h), scores[i], class_ids[i]))
    return results


def draw_detections(img, detections):
    """在图上画检测框和标签（直接修改原图）"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    for x1, y1, x2, y2, conf, cls_id in detections:
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        label = f'{CLASS_NAMES[cls_id]} {conf:.2f}'
        # 检测框
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        # 标签：黑色描边 + 白色文字，无填充背景
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
        ty = y1 - 6 if y1 - 6 > th else y1 + th + 6
        # 黑色描边（粗）
        cv2.putText(img, label, (x1, ty), font, font_scale, (0, 0, 0), font_thickness + 2, cv2.LINE_AA)
        # 白色文字（细）
        cv2.putText(img, label, (x1, ty), font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)
    return img


class Detector:
    """OpenCV DNN YOLOv5 推理器"""

    def __init__(self, weights=WEIGHTS, input_size=INPUT_SIZE,
                 conf_thres=CONF_THRES, iou_thres=IOU_THRES, use_cuda=False):
        self.net = cv2.dnn.readNetFromONNX(weights)
        if use_cuda:
            try:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                print("[Detector] 使用 CUDA 加速")
            except Exception:
                print("[Detector] CUDA 不可用，回退 CPU")
        self.input_size = input_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

    def detect(self, img):
        """
        对 BGR 图像推理，返回画好框的图像。
        img: numpy BGR 图像
        return: 画好框的 BGR 图像
        """
        orig_h, orig_w = img.shape[:2]
        lb_img, r, pad = letterbox(img, self.input_size)
        blob = cv2.dnn.blobFromImage(lb_img, 1 / 255.0,
                                    (self.input_size, self.input_size),
                                    swapRB=True, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()[0]  # (25200, 5+nc)
        dets = postprocess(out, r, pad, (orig_h, orig_w),
                           self.conf_thres, self.iou_thres)
        return draw_detections(img, dets)
