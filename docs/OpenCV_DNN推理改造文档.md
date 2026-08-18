# OpenCV DNN 推理改造文档

本文档记录将 YOLOv5 推理从 PyTorch 官方框架改为纯 OpenCV DNN 的完整过程，包括模型导出、推理模块实现和踩坑记录。

---

## 一、改造背景

原代码通过 YOLOv5 官方 API 推理，存在以下问题：

- 依赖 PyTorch（2GB+），安装包臃肿，启动慢
- 依赖 `models/`、`utils/` 几十个框架文件
- PyTorch 2.6+ 默认 `weights_only=True`，加载旧 `.pt` 权重报 `_pickle.UnpicklingError`
- CPU 推理时 PyTorch 运行时开销大

改造目标：只用 `cv2.dnn.readNetFromONNX` 加载 ONNX 模型推理，去掉 PyTorch 和整个 YOLOv5 框架依赖。

---

## 二、ONNX 模型导出

### 2.1 导出环境

- PyTorch 2.7.0+cu128
- 导出时需设置环境变量 `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`（onnx 包与 protobuf 版本冲突，不设会报错）
- opset 版本：12

### 2.2 坑 1：ScatterND 算子导致 OpenCV DNN 堆崩溃

**现象**：`cv2.dnn.readNetFromONNX` 加载成功，但 `net.forward()` 直接堆崩溃，退出码 -1073740940（0xC0000374），无任何 Python 异常。

**排查**：用 onnx 库检查模型算子列表，发现包含 `ScatterND` 算子：

```python
import onnx
m = onnx.load('./weights/best.onnx')
ops = set(n.op_type for n in m.graph.node)
# {'Add', 'Concat', 'Conv', ..., 'ScatterND', ...}
```

OpenCV DNN 不支持 `ScatterND`。

**根因**：YOLOv5 Detect 层（`models/yolo.py`）默认 `inplace=True`，其 forward 中的切片赋值：

```python
if self.inplace:
    y[..., 0:2] = (y[..., 0:2] * 2 - 0.5 + self.grid[i]) * self.stride[i]
    y[..., 2:4] = (y[..., 2:4] * 2) ** 2 * self.anchor_grid[i]
```

这种 inplace 切片赋值在 ONNX 导出时会生成 `ScatterND` 节点。

**解决**：导出前关闭 inplace，让 Detect 层走 `torch.cat` 分支：

```python
model.model[-1].inplace = False
```

`inplace=False` 分支使用 `torch.cat((xy, wh, y[..., 4:]), -1)`，只产生 Concat 算子，OpenCV DNN 支持。

### 2.3 坑 2：Detect 层返回元组导致输出格式错误

**现象**：ScatterND 修复后 OpenCV 不再崩溃，但输出 shape 是 `(1, 3, 20, 20, 9)` 而非预期的 `(1, 25200, 9)`。

**根因**：Detect.forward 在推理模式返回元组：

```python
return x if self.training else (torch.cat(z, 1), x)
```

- 第一个元素 `torch.cat(z, 1)` 是拼接后的预测结果 `(1, 25200, 9)`
- 第二个元素 `x` 是多尺度原始特征图

ONNX 导出会产生两个输出，OpenCV DNN 默认拿到的不是拼接后的那个。

**解决**：用 wrapper 类只返回第一个输出：

```python
class YOLOv5Export(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        return self.model(x)[0]  # 只取拼接后的 (1, 25200, 9)
```

### 2.4 完整导出脚本

```python
import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import torch
import torch.nn as nn
from models.experimental import attempt_load

# 加载模型
model = attempt_load('./weights/best.pt', map_location='cpu')
model.model[-1].inplace = False          # 关键：避免 ScatterND
model.eval()

# wrapper：只输出拼接后的预测结果
class Wrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, x):
        return self.m(x)[0]

wrapper = Wrapper(model)
wrapper.eval()

# 预热一次，让 grid 提前构建
with torch.no_grad():
    wrapper(torch.zeros(1, 3, 640, 640))

# 导出
torch.onnx.export(
    wrapper,
    torch.zeros(1, 3, 640, 640),
    './weights/best.onnx',
    input_names=['images'],
    output_names=['output'],
    opset_version=12,
)

# 验证算子列表
import onnx
m = onnx.load('./weights/best.onnx')
ops = set(n.op_type for n in m.graph.node)
print('Operations:', sorted(ops))
assert 'ScatterND' not in ops
```

导出后算子列表：`['Add', 'Concat', 'Constant', 'Conv', 'MaxPool', 'Mul', 'Pow', 'Reshape', 'Resize', 'Sigmoid', 'Slice', 'Sub', 'Transpose']`，全部为 OpenCV DNN 支持的基础算子。

### 2.5 模型信息

| 项目 | 值 |
|------|-----|
| 权重文件 | `weights/best.onnx`（28.7 MB） |
| 输入 | `(1, 3, 640, 640)`，RGB，归一化到 [0,1] |
| 输出 | `(1, 25200, 9)` |
| 输出格式 | `[cx, cy, w, h, obj_conf, car, person, motorcycle, bicycle]` |
| 类别数 | 4（car / person / motorcycle / bicycle） |
| 25200 来源 | 80²×3 + 40²×3 + 20²×3（三个检测尺度） |

---

## 三、detector.py 模块实现

推理逻辑全部在独立的 `detector.py` 中，window.py 只通过 `from detector import Detector, WEIGHTS` 调用。

### 3.1 模块结构

```
detector.py
├── 配置常量（WEIGHTS, INPUT_SIZE, CONF_THRES, IOU_THRES, CLASS_NAMES, CLASS_COLORS）
├── letterbox()          # 预处理：等比缩放 + padding
├── postprocess()        # 后处理：置信度过滤 + 坐标还原 + NMS
├── draw_detections()    # 画框和标签
└── Detector 类          # 推理器（加载模型 + detect 接口）
```

### 3.2 预处理：letterbox

替代原 `utils.augmentations.letterbox`，逻辑一致：等比缩放后用灰色 (114,114,114) padding 到 640×640，返回缩放比和 padding 偏移量供后处理还原坐标。

```python
def letterbox(img, new_shape=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape - new_w) / 2, (new_shape - new_h) / 2
    if (w, h) != (new_w, new_h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)
```

然后用 `cv2.dnn.blobFromImage` 一步完成归一化和 BGR→RGB：

```python
blob = cv2.dnn.blobFromImage(lb_img, 1/255.0, (640, 640), swapRB=True, crop=False)
```

### 3.3 后处理：postprocess

替代原 `non_max_suppression` + `scale_coords`，流程：

1. 遍历 25200 个候选框，`obj_conf < conf_thres` 跳过
2. 取最大类别置信度，`conf = obj_conf × class_conf`，再过滤
3. cxcywh → xyxy，减去 padding 再除以缩放比，还原到原图坐标
4. 裁剪坐标到原图范围内，过滤无效框
5. `cv2.dnn.NMSBoxes` 非极大值抑制

```python
def postprocess(out, r, pad, orig_shape, conf_thres=0.25, iou_thres=0.45):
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
        x1 = (cx - w/2 - pad_x) / r
        y1 = (cy - h/2 - pad_y) / r
        x2 = (cx + w/2 - pad_x) / r
        y2 = (cy + h/2 - pad_y) / r
        x1 = max(0, min(x1, orig_w))
        y1 = max(0, min(y1, orig_h))
        x2 = max(0, min(x2, orig_w))
        y2 = max(0, min(y2, orig_h))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2-x1, y2-y1])
        scores.append(conf)
        class_ids.append(cls_id)
    if not boxes:
        return []
    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thres, iou_thres)
    return [(int(boxes[i][0]), int(boxes[i][1]),
             int(boxes[i][0]+boxes[i][2]), int(boxes[i][1]+boxes[i][3]),
             scores[i], class_ids[i]) for i in indices]
```

### 3.4 画框：draw_detections

替代原 `utils.plots.Annotator`（依赖 Arial.ttf），纯 OpenCV 实现。

标签样式：无填充背景，黑色描边 + 白色文字，在任何背景上都清晰可读；框顶部空间不足时标签自动显示在框内下方。

```python
def draw_detections(img, detections):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    for x1, y1, x2, y2, conf, cls_id in detections:
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        label = f'{CLASS_NAMES[cls_id]} {conf:.2f}'
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
        ty = y1 - 6 if y1 - 6 > th else y1 + th + 6
        # 黑色描边（粗）
        cv2.putText(img, label, (x1, ty), font, font_scale,
                    (0, 0, 0), font_thickness + 2, cv2.LINE_AA)
        # 白色文字（细）
        cv2.putText(img, label, (x1, ty), font, font_scale,
                    (255, 255, 255), font_thickness, cv2.LINE_AA)
    return img
```

### 3.5 Detector 类

```python
class Detector:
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
        """对 BGR 图像推理，返回画好框的 BGR 图像"""
        orig_h, orig_w = img.shape[:2]
        lb_img, r, pad = letterbox(img, self.input_size)
        blob = cv2.dnn.blobFromImage(lb_img, 1/255.0,
                                    (self.input_size, self.input_size),
                                    swapRB=True, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()[0]
        dets = postprocess(out, r, pad, (orig_h, orig_w),
                           self.conf_thres, self.iou_thres)
        return draw_detections(img, dets)
```

- 默认 CPU 推理，`use_cuda=True` 可启用 GPU（需 OpenCV 编译 CUDA 支持）
- 置信度和 IoU 阈值可在构造时自定义
- `detect()` 接收 BGR numpy 数组，返回画好框的 BGR numpy 数组

---

## 四、推理流程对比

### 修改前（PyTorch）

```
letterbox (utils.augmentations)
→ transpose HWC→CHW, BGR→RGB
→ torch.from_numpy → .to(device) → .float() / 255.0
→ model(im) PyTorch 推理
→ non_max_suppression (utils.general)
→ scale_coords 坐标还原
→ Annotator 画框 (utils.plots)
```

### 修改后（OpenCV DNN）

```
letterbox (detector.py 自实现)
→ cv2.dnn.blobFromImage（一步完成归一化 + BGR→RGB + NCHW）
→ net.setInput + net.forward()
→ postprocess（置信度过滤 + 坐标还原 + cv2.dnn.NMSBoxes）
→ draw_detections（cv2.rectangle + cv2.putText 描边文字）
```

---

## 五、性能参考

| 指标 | PyTorch CPU | OpenCV DNN CPU |
|------|-------------|----------------|
| 单帧推理（640×640） | ~200-300ms | ~220ms |
| 内存占用 | 需加载 PyTorch 运行时（1-2GB） | 仅 OpenCV（约 100-200MB） |
| 启动时间 | 需初始化 PyTorch/CUDA | 几乎瞬时 |
| 依赖体积 | PyTorch 2GB+ | OpenCV ~60MB |

GPU 加速可通过 `Detector(use_cuda=True)` 启用，需 OpenCV 带 CUDA 编译。

---

## 六、删除的 YOLOv5 框架文件

改造后 window.py 和 detector.py 不再依赖任何 YOLOv5 模块，以下文件/目录已删除：

- `models/`（common.py, experimental.py, yolo.py 等）
- `utils/`（augmentations.py, general.py, plots.py, datasets.py, torch_utils.py 等）
- `detect.py`, `train.py`, `val.py`, `export.py`, `hubconf.py`
- `data/` 下的 yaml 配置和 hyps/scripts
- `pretrained/`（yolov5s/m/l.pt）
- `runs/`
- `requirements.txt`, `setup.cfg`, `Arial.ttf`, `data_gen.py` 等
