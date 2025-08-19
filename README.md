# NPUolo

使用Intel NPU加速YOLO目标检测推理的Python库。

## 功能特性

- 🚀 支持Intel NPU硬件加速推理
- 🎯 兼容YOLOv8、YOLOv9等主流YOLO模型
- 📷 支持图像、视频文件和实时摄像头推理
- ⚡ 优化的预处理和后处理流程
- 🛠️ 简单易用的命令行接口
- 📊 内置性能基准测试工具

## 系统要求

- Python 3.8+
- Intel CPU 支持NPU (如Intel Core Ultra处理器)
- OpenVINO 2025.2.0+

## 安装

### 使用uv (推荐)

```bash
# 克隆仓库
git clone https://github.com/your-username/NPUolo.git
cd NPUolo

# 安装依赖
uv sync
```

### 使用pip

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 准备ONNX模型

如果你有PyTorch的YOLO模型(.pt文件)，可以使用提供的转换脚本：

```bash
# 下载YOLOv8模型并转换为ONNX
python convert_model.py yolov8n.pt --output yolov8n.onnx

# 自定义转换参数
python convert_model.py yolov8n.pt \\
    --output yolov8n_640.onnx \\
    --size 640 640 \\
    --opset 11
```

### 2. 运行推理

```bash
# 图像推理
python main.py --model yolov8n.onnx --input image.jpg --show

# 视频推理
python main.py --model yolov8n.onnx --input video.mp4 --output output.mp4

# 实时摄像头推理
python main.py --model yolov8n.onnx --show

# 指定推理设备
python main.py --model yolov8n.onnx --device NPU --input image.jpg --show

# 调整推理参数
python main.py --model yolov8n.onnx \\
    --input image.jpg \\
    --conf 0.5 \\
    --nms 0.4 \\
    --show
```

### 3. 性能基准测试

```bash
# 单设备性能测试
python benchmark.py --model yolov8n.onnx --device NPU --runs 100

# 多设备性能比较
python benchmark.py --model yolov8n.onnx --devices NPU CPU GPU

# 保存测试结果
python benchmark.py --model yolov8n.onnx --device NPU --output results.json
```

## 命令行参数

### 主推理脚本 (main.py)

```bash
python main.py [选项]

必需参数:
  --model MODEL         ONNX模型文件路径

可选参数:
  --input INPUT         输入图像/视频文件路径 (默认使用摄像头)
  --output OUTPUT       输出文件路径
  --device DEVICE       推理设备 (NPU/CPU/GPU, 默认: NPU)
  --conf CONF           置信度阈值 (默认: 0.5)
  --nms NMS             NMS阈值 (默认: 0.4)
  --show                显示推理结果
```

### 模型转换脚本 (convert_model.py)

```bash
python convert_model.py [选项] input_model

位置参数:
  input                 输入模型路径 (.pt文件)

可选参数:
  -o OUTPUT, --output OUTPUT  输出ONNX文件路径
  --size HEIGHT WIDTH         输入图像尺寸 (默认: 640 640)
  --opset OPSET              ONNX操作集版本 (默认: 11)
  --no-simplify              不简化模型
  --dynamic                  使用动态输入尺寸
```

### 基准测试脚本 (benchmark.py)

```bash
python benchmark.py [选项]

必需参数:
  --model MODEL         ONNX模型文件路径

可选参数:
  --device DEVICE       推理设备 (默认: NPU)
  --devices DEVICES     要比较的设备列表
  --warmup WARMUP       预热次数 (默认: 10)
  --runs RUNS           测试次数 (默认: 100)
  --size WIDTH HEIGHT   输入图像尺寸 (默认: 640 640)
  --output OUTPUT       结果保存文件路径 (JSON格式)
```

## 使用示例

### Python API

```python
from main import NPUYOLOInference
import cv2

# 初始化推理器
inferencer = NPUYOLOInference("yolov8n.onnx", device="NPU")

# 加载图像
image = cv2.imread("image.jpg")

# 执行推理
detections = inferencer.infer(image, conf_threshold=0.5, nms_threshold=0.4)

# 绘制结果
result_image = inferencer.draw_detections(image, detections)

# 显示结果
cv2.imshow("Detection Results", result_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

### 检测结果格式

```python
# 每个检测结果的格式
detection = {
    'bbox': [x1, y1, x2, y2],        # 边界框坐标
    'confidence': 0.85,               # 置信度
    'class_id': 0,                    # 类别ID
    'class_name': 'person'            # 类别名称
}
```

## 性能优化建议

1. **NPU优化**：
   - 确保使用Intel NPU兼容的处理器
   - 安装最新的Intel NPU驱动程序
   - 使用OpenVINO优化的模型格式

2. **模型优化**：
   - 选择适合的输入尺寸 (640x640 vs 1280x1280)
   - 使用量化模型以提高推理速度
   - 考虑使用简化的ONNX模型

3. **推理优化**：
   - 批量处理多个图像
   - 合理设置置信度阈值
   - 优化NMS参数

## 故障排除

### 常见问题

1. **NPU设备不可用**：
   ```
   设备 NPU 不可用，切换到 CPU
   ```
   - 检查Intel NPU驱动程序是否正确安装
   - 确认处理器支持NPU功能
   - 验证OpenVINO版本是否支持NPU

2. **模型加载失败**：
   ```
   模型文件不存在: model.onnx
   ```
   - 检查模型文件路径是否正确
   - 确认ONNX模型文件完整性
   - 验证模型是否为有效的ONNX格式

3. **推理精度问题**：
   - 调整置信度阈值 (--conf)
   - 优化NMS阈值 (--nms)
   - 检查输入图像预处理

### 调试模式

启用详细日志输出：

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request！

## 更新日志

### v0.1.0
- 初始版本发布
- 支持NPU推理
- 基本的YOLO模型支持
- 命令行工具
