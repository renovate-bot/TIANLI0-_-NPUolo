"""
NPUolo配置文件
"""

# 默认推理参数
DEFAULT_INFERENCE_CONFIG = {
    "confidence_threshold": 0.5,
    "nms_threshold": 0.4,
    "input_size": (640, 640),
    "device": "NPU",
}

# 支持的图像格式
SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]

# 支持的视频格式
SUPPORTED_VIDEO_FORMATS = [".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"]

# COCO数据集类别名称
COCO_CLASS_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]

# 类别颜色映射 (BGR格式)
CLASS_COLORS = {
    "person": (255, 0, 0),  # 蓝色
    "car": (0, 255, 0),  # 绿色
    "truck": (0, 0, 255),  # 红色
    "bus": (255, 255, 0),  # 青色
    "bicycle": (255, 0, 255),  # 品红色
    "motorcycle": (0, 255, 255),  # 黄色
}

# OpenVINO设备配置
DEVICE_CONFIG = {
    "NPU": {
        "description": "Intel Neural Processing Unit",
        "performance_hint": "THROUGHPUT",
    },
    "CPU": {
        "description": "Central Processing Unit",
        "performance_hint": "LATENCY",
        "num_threads": 4,
    },
    "GPU": {
        "description": "Graphics Processing Unit",
        "performance_hint": "THROUGHPUT",
    },
}

# 模型配置
MODEL_CONFIG = {
    "yolov8n": {
        "input_size": (640, 640),
        "num_classes": 80,
        "anchors": None,  # YOLOv8不使用锚点
    },
    "yolov8s": {
        "input_size": (640, 640),
        "num_classes": 80,
        "anchors": None,
    },
    "yolov8m": {
        "input_size": (640, 640),
        "num_classes": 80,
        "anchors": None,
    },
    "yolov8l": {
        "input_size": (640, 640),
        "num_classes": 80,
        "anchors": None,
    },
    "yolov8x": {
        "input_size": (640, 640),
        "num_classes": 80,
        "anchors": None,
    },
}

# 基准测试配置
BENCHMARK_CONFIG = {
    "warmup_runs": 10,
    "test_runs": 100,
    "input_sizes": [(320, 320), (640, 640), (1280, 1280)],
    "devices": ["NPU", "CPU", "GPU"],
}

# 日志配置
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {"format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"},
    },
    "handlers": {
        "default": {
            "level": "INFO",
            "formatter": "standard",
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stdout",
        },
    },
    "loggers": {"": {"handlers": ["default"], "level": "INFO", "propagate": False}},
}
