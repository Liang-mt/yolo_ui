# -*- coding: utf-8 -*-
"""
YOLOv5 目标检测系统 —— PyQt5 界面
推理逻辑见 detector.py（纯 OpenCV DNN，无需 PyTorch）。
"""
import sys
import threading

import cv2
import numpy as np
from PIL import Image
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *

from detector import Detector, WEIGHTS

# 视频帧在子线程缩放到的最大宽度（主线程再按控件大小自适应）
VID_MAX_WIDTH = 1280


class ImageLabel(QLabel):
    """自适应大小的图片显示标签：窗口缩放时自动等比重绘"""

    def __init__(self, min_w=400, min_h=300):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(min_w, min_h)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._pixmap = None

    def setImage(self, pixmap):
        self._pixmap = pixmap
        self._update_display()

    def clear(self):
        self._pixmap = None
        super().clear()

    def _update_display(self):
        if self._pixmap is not None and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_display()


class VideoThread(QThread):
    """
    常驻视频检测线程（只创建一次，反复复用）。
    cap 的 open/read/release 全部在本线程内，主线程只通过标志通信。
    """
    frame_ready = pyqtSignal(np.ndarray)
    source_stopped = pyqtSignal()

    def __init__(self, detector, max_width=VID_MAX_WIDTH):
        super().__init__()
        self.detector = detector
        self.max_width = max_width
        self._cap = None
        self._pending = None          # (source, is_webcam)
        self._stop_current = False
        self._running = True
        self._lock = threading.Lock()

    def open_source(self, source, is_webcam):
        with self._lock:
            self._pending = (source, is_webcam)
            self._stop_current = False

    def stop_source(self):
        with self._lock:
            self._pending = None
            self._stop_current = True

    def shutdown(self):
        self._running = False
        with self._lock:
            self._pending = None
            self._stop_current = True

    def run(self):
        while self._running:
            source, is_webcam = self._wait_for_source()
            if source is None:
                break

            cap = self._open_capture(source, is_webcam)
            if cap is None:
                self.source_stopped.emit()
                continue

            self._cap = cap
            self._detect_loop(cap, is_webcam)
            cap.release()
            self._cap = None
            self.source_stopped.emit()

    def _wait_for_source(self):
        while self._running:
            with self._lock:
                if self._pending is not None:
                    source, is_webcam = self._pending
                    self._pending = None
                    self._stop_current = False
                    return source, is_webcam
            self.msleep(50)
        return None, False

    def _open_capture(self, source, is_webcam):
        for _ in range(2):
            if not self._running:
                return None
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if is_webcam else cv2.VideoCapture(source)
            if cap.isOpened():
                return cap
            cap.release()
            self.msleep(100)
        print(f"无法打开视频源: {source}")
        return None

    def _detect_loop(self, cap, is_webcam):
        while self._running:
            with self._lock:
                if self._pending is not None or self._stop_current:
                    break
            ret, frame = cap.read()
            if not ret:
                break
            # 摄像头左右镜像翻转
            if is_webcam:
                frame = cv2.flip(frame, 1)
            # 推理 + 画框
            result = self.detector.detect(frame)
            # 限制传输宽度，避免帧过大
            h, w = result.shape[:2]
            if w > self.max_width:
                scale = self.max_width / w
                result = cv2.resize(result, (self.max_width, int(h * scale)))
            self.frame_ready.emit(result)


class MainWindow(QTabWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Yolov5目标检测系统')
        self.resize(1400, 900)
        self.setMinimumSize(1000, 700)
        self.setWindowIcon(QIcon("images/UI/xf.jpg"))
        self.img2predict = ""

        # 加载模型
        self.detector = Detector(WEIGHTS)

        self.initUI()

        # 常驻视频线程
        self._vid_thread = VideoThread(self.detector)
        self._vid_thread.frame_ready.connect(self._on_frame)
        self._vid_thread.source_stopped.connect(self._on_source_stopped)
        self._vid_thread.start()

    # ---------- 按钮工厂 ----------
    def _create_button(self, text, slot):
        btn = QPushButton(text)
        btn.setFont(QFont('楷体', 14))
        btn.setStyleSheet(
            "QPushButton{color:white}"
            "QPushButton:hover{background-color: rgb(2,110,180);}"
            "QPushButton{background-color:rgb(48,124,208)}"
            "QPushButton{border:2px}"
            "QPushButton{border-radius:5px}"
            "QPushButton{padding:5px 5px}"
            "QPushButton{margin:5px 5px}")
        btn.clicked.connect(slot)
        return btn

    # ---------- BGR numpy → QPixmap ----------
    @staticmethod
    def _np_to_pixmap(img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        q_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(q_img)

    # ---------- PIL 读取图片 → BGR numpy（兼容中文路径/特殊格式） ----------
    @staticmethod
    def _imread(path):
        img_pil = Image.open(path).convert('RGB')
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    # ---------- 在 ImageLabel 上等比显示 BGR 图像 ----------
    def _show_img(self, label, img_bgr):
        label.setImage(self._np_to_pixmap(img_bgr))

    # ---------- 在 ImageLabel 上等比显示占位图 ----------
    def _show_placeholder(self, label, path):
        label.setImage(QPixmap(path))

    # ---------- 界面初始化 ----------
    def initUI(self):
        font_title = QFont('楷体', 16)

        # ===== 图片检测界面 =====
        img_widget = QWidget()
        img_layout = QVBoxLayout()
        img_layout.setContentsMargins(20, 10, 20, 10)
        img_layout.setSpacing(8)
        img_title = QLabel("图片识别功能")
        img_title.setFont(font_title)
        img_title.setAlignment(Qt.AlignCenter)

        mid_widget = QWidget()
        mid_layout = QHBoxLayout()
        mid_layout.setSpacing(16)
        self.left_img = ImageLabel(400, 300)
        self.right_img = ImageLabel(400, 300)
        self._show_placeholder(self.left_img, "images/UI/up.jpeg")
        self._show_placeholder(self.right_img, "images/UI/right.jpeg")
        mid_layout.addWidget(self.left_img, 1)
        mid_layout.addWidget(self.right_img, 1)
        mid_widget.setLayout(mid_layout)

        img_layout.addWidget(img_title)
        img_layout.addWidget(mid_widget, 1)
        img_layout.addWidget(self._create_button("上传图片", self.upload_img))
        img_layout.addWidget(self._create_button("开始检测", self.detect_img))
        img_widget.setLayout(img_layout)

        # ===== 视频检测界面 =====
        vid_widget = QWidget()
        vid_layout = QVBoxLayout()
        vid_layout.setContentsMargins(20, 10, 20, 10)
        vid_layout.setSpacing(8)
        vid_title = QLabel("视频检测功能")
        vid_title.setFont(font_title)
        vid_title.setAlignment(Qt.AlignCenter)
        self.vid_img = ImageLabel(640, 360)
        self._show_placeholder(self.vid_img, "images/UI/up.jpeg")

        self.webcam_detection_btn = self._create_button("摄像头实时监测", self.open_cam)
        self.mp4_detection_btn = self._create_button("视频文件检测", self.open_mp4)
        self.vid_stop_btn = self._create_button("停止检测", self.close_vid)

        vid_layout.addWidget(vid_title)
        vid_layout.addWidget(self.vid_img, 1)
        vid_layout.addWidget(self.webcam_detection_btn)
        vid_layout.addWidget(self.mp4_detection_btn)
        vid_layout.addWidget(self.vid_stop_btn)
        vid_widget.setLayout(vid_layout)

        self.addTab(img_widget, '图片检测')
        self.addTab(vid_widget, '视频检测')
        self.setTabIcon(0, QIcon('images/UI/up.jpeg'))
        self.setTabIcon(1, QIcon('images/UI/up.jpeg'))

    # ---------- 上传图片 ----------
    def upload_img(self):
        fileName, _ = QFileDialog.getOpenFileName(self, 'Choose file', '', '*.jpg *.png *.tif *.jpeg *.bmp *.webp')
        if fileName:
            try:
                im0 = self._imread(fileName)
            except Exception as e:
                QMessageBox.warning(self, "错误", f"无法读取图片: {e}")
                return
            self.img2predict = fileName
            self._show_img(self.left_img, im0)
            self._show_placeholder(self.right_img, "images/UI/right.jpeg")

    # ---------- 检测图片 ----------
    def detect_img(self):
        if self.img2predict == "":
            QMessageBox.warning(self, "请上传", "请先上传图片再进行检测")
            return
        try:
            img = self._imread(self.img2predict)
        except Exception as e:
            QMessageBox.warning(self, "错误", f"无法读取图片: {e}")
            return
        result = self.detector.detect(img)
        self._show_img(self.right_img, result)

    # ---------- 窗口关闭 ----------
    def closeEvent(self, event):
        reply = QMessageBox.question(self, 'quit', "Are you sure?",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            self._vid_thread.shutdown()
            self._vid_thread.wait(2000)
            event.accept()
        else:
            event.ignore()

    # ---------- 视频线程槽函数 ----------
    def _on_frame(self, frame_bgr):
        self._show_img(self.vid_img, frame_bgr)

    def _on_source_stopped(self):
        self.webcam_detection_btn.setEnabled(True)
        self.mp4_detection_btn.setEnabled(True)
        self._show_placeholder(self.vid_img, "images/UI/up.jpeg")

    # ---------- 开启摄像头 ----------
    def open_cam(self):
        self.webcam_detection_btn.setEnabled(False)
        self.mp4_detection_btn.setEnabled(False)
        self.vid_stop_btn.setEnabled(True)
        self._vid_thread.open_source(0, True)

    # ---------- 开启视频文件 ----------
    def open_mp4(self):
        fileName, _ = QFileDialog.getOpenFileName(self, 'Choose file', '', '*.mp4 *.avi')
        if fileName:
            self.webcam_detection_btn.setEnabled(False)
            self.mp4_detection_btn.setEnabled(False)
            self.vid_stop_btn.setEnabled(True)
            self._vid_thread.open_source(fileName, False)

    # ---------- 停止检测 ----------
    def close_vid(self):
        self._vid_thread.stop_source()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    mainWindow = MainWindow()
    mainWindow.show()
    sys.exit(app.exec_())
