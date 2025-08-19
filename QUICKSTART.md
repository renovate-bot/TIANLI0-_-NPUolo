# NPUolo 快速开始指南

## 安装验证

首先运行安装验证脚本确保所有依赖正确安装：

```bash
python verify_install.py
```

## 基本使用流程

### 1. 准备YOLO模型

如果你没有ONNX模型，可以从PyTorch模型转换：

```bash
# 下载YOLOv8模型 (如果还没有)
# 你可以从 https://github.com/ultralytics/ultralytics 下载预训练模型

# 转换为ONNX格式
python convert_model.py yolov8n.pt --output yolov8n.onnx
```

### 2. 运行推理

```bash
# 图像推理
python main.py --model yolov8n.onnx --input test_image.jpg --show

# 视频推理
python main.py --model yolov8n.onnx --input test_video.mp4 --output result.mp4

# 实时摄像头推理
python main.py --model yolov8n.onnx --show

# 使用NPU加速
python main.py --model yolov8n.onnx --device NPU --input test_image.jpg --show
```

### 3. 性能测试

```bash
# 单设备性能测试
python benchmark.py --model yolov8n.onnx --device NPU

# 多设备性能比较
python benchmark.py --model yolov8n.onnx --devices NPU CPU GPU
```

### 4. 运行示例

```bash
python examples.py
```

## 常用参数说明

### 推理参数

- `--model`: ONNX模型文件路径 (必需)
- `--input`: 输入文件路径 (图像/视频)，不指定则使用摄像头
- `--output`: 输出文件保存路径
- `--device`: 推理设备 (NPU/CPU/GPU)
- `--conf`: 置信度阈值 (0.0-1.0，默认0.5)
- `--nms`: NMS阈值 (0.0-1.0，默认0.4)
- `--show`: 显示推理结果

### 转换参数

- `--size`: 输入图像尺寸，格式为 HEIGHT WIDTH (默认640 640)
- `--opset`: ONNX操作集版本 (默认11)
- `--dynamic`: 使用动态输入尺寸
- `--no-simplify`: 不简化模型

### 基准测试参数

- `--warmup`: 预热次数 (默认10)
- `--runs`: 测试次数 (默认100)
- `--output`: 结果保存路径 (JSON格式)

## Python API 使用

```python
from main import NPUYOLOInference
import cv2

# 初始化推理器
inferencer = NPUYOLOInference("yolov8n.onnx", device="NPU")

# 加载图像
image = cv2.imread("test_image.jpg")

# 执行推理
detections = inferencer.infer(image, conf_threshold=0.5, nms_threshold=0.4)

# 绘制结果
result_image = inferencer.draw_detections(image, detections)

# 显示或保存结果
cv2.imshow("Result", result_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

## 故障排除

### NPU不可用

如果看到 "设备 NPU 不可用，切换到 CPU" 消息：

1. 确认使用支持NPU的Intel处理器
2. 安装最新的NPU驱动程序
3. 检查OpenVINO版本是否支持NPU

### 性能优化建议

1. **模型选择**: 
   - YOLOv8n: 最快，适合实时应用
   - YOLOv8s/m: 平衡速度和精度
   - YOLOv8l/x: 最高精度，较慢

2. **输入尺寸**:
   - 640x640: 平衡精度和速度
   - 320x320: 更快但精度较低
   - 1280x1280: 更高精度但较慢

3. **参数调整**:
   - 提高conf阈值：减少误检，提高速度
   - 降低nms阈值：减少重复检测

## 支持的格式

### 图像格式
- JPG/JPEG
- PNG
- BMP
- TIFF

### 视频格式
- MP4
- AVI
- MOV
- MKV
- WMV

## 获取帮助

```bash
# 查看命令行帮助
python main.py --help
python convert_model.py --help
python benchmark.py --help
```
