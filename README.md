# YOLOv5 目标检测系统

基于 OpenCV DNN 的轻量级目标检测系统，提供图片检测、视频文件检测和摄像头实时检测功能。无需 PyTorch，仅依赖 OpenCV + PyQt5。

## 功能特性

- **图片检测**：上传本地图片进行目标检测，支持 jpg/png/bmp/webp/tiff 等格式，兼容中文路径
- **视频文件检测**：播放并检测 mp4/avi 视频文件
- **摄像头实时检测**：调用本地摄像头实时检测，画面左右镜像翻转
- **纯 OpenCV DNN 推理**：不依赖 PyTorch，启动快、内存占用低
- **自适应界面**：窗口支持缩放、最大化、全屏，图片等比缩放不变形
- **检测类别**：car（汽车）、person（人）、motorcycle（摩托车）、bicycle（自行车）

## 项目结构

```
yolov5/
├── window.py              # PyQt5 主界面（UI + 视频线程）
├── detector.py            # OpenCV DNN 推理模块
├── weights/
│   ├── best.onnx          # ONNX 模型（推理用，28.7 MB）
│   └── best.pt            # 原始 PyTorch 权重（备份，可删除）
├── images/                # UI 资源图片
│   └── UI/
├── docs/                  # 开发文档
│   ├── OpenCV_DNN推理改造文档.md
│   ├── 图片识别功能修改文档.md
│   └── 视频检测问题修复文档.md
└── README.md
```

## 环境依赖

- Python 3.8+
- opencv-python
- numpy
- Pillow
- PyQt5

安装依赖：

```bash
pip install opencv-python numpy Pillow PyQt5
```

## 快速开始

```bash
python window.py
```

程序启动后自动加载 `weights/best.onnx` 模型，打开图形界面。

## 使用说明

### 图片检测

1. 切换到「图片检测」标签页
2. 点击「上传图片」选择本地图片（左侧显示原图）
3. 点击「开始检测」（右侧显示检测结果）

### 视频文件检测

1. 切换到「视频检测」标签页
2. 点击「视频文件检测」选择 mp4/avi 文件
3. 点击「停止检测」可随时停止

### 摄像头检测

1. 切换到「视频检测」标签页
2. 点击「摄像头实时监测」打开摄像头
3. 点击「停止检测」关闭摄像头

视频源之间可反复切换（每次先点停止再切换），不会卡死或崩溃。

## 模型信息

| 项目 | 说明 |
|------|------|
| 模型格式 | ONNX（opset 12） |
| 输入尺寸 | 640 × 640 |
| 输出格式 | (1, 25200, 9)：[cx, cy, w, h, obj_conf, car, person, motorcycle, bicycle] |
| 置信度阈值 | 0.25 |
| NMS IoU 阈值 | 0.45 |
| CPU 推理速度 | 约 220ms/帧 |

### GPU 加速

默认使用 CPU 推理。如需 GPU 加速，修改 `window.py` 中 Detector 初始化：

```python
self.detector = Detector(WEIGHTS, use_cuda=True)
```

需要 OpenCV 编译时包含 CUDA 支持。

## 界面尺寸

- 初始窗口大小：1400 × 900
- 最小窗口大小：1000 × 700
- 图片和视频显示区域随窗口自适应等比缩放

## 开发文档

详细的修改记录和技术细节见 `docs/` 目录：

- [OpenCV DNN 推理改造文档](docs/OpenCV_DNN推理改造文档.md) — ONNX 导出踩坑（ScatterND 崩溃、元组输出）、推理模块实现
- [图片识别功能修改文档](docs/图片识别功能修改文档.md) — PIL 图片读取、自适应显示、标签样式、UI 调整
- [视频检测问题修复文档](docs/视频检测问题修复文档.md) — 闪屏/卡死问题三轮排查与线程架构重构
