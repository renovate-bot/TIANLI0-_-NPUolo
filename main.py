import argparse
import cv2
import numpy as np
import openvino as ov
from pathlib import Path
import time
import logging
from typing import List, Dict, Any, Optional, Tuple

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NPUYOLOInference:
    """使用OpenVINO NPU推理YOLO模型的类"""

    def __init__(self, model_path: str, device: str = "NPU"):
        """
        初始化推理器

        Args:
            model_path: ONNX模型文件路径
            device: 推理设备，默认为NPU
        """
        self.model_path = Path(model_path)
        self.device = device
        self.core = ov.Core()
        self.compiled_model: Optional[ov.CompiledModel] = None
        self.input_shape: Optional[Tuple[int, ...]] = None
        self.output_shape: Optional[Tuple[int, ...]] = None
        self.orig_h: int = 0
        self.orig_w: int = 0

        # YOLO类别名称 (COCO数据集)
        self.class_names = [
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

        self._load_model()

    def _load_model(self) -> None:
        """加载和编译模型"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        logger.info(f"正在加载模型: {self.model_path}")

        # 读取模型
        model = self.core.read_model(self.model_path)

        # 获取输入输出信息
        self.input_shape = tuple(model.input().shape)
        self.output_shape = tuple(model.output().shape)

        logger.info(f"输入形状: {self.input_shape}")
        logger.info(f"输出形状: {self.output_shape}")

        # 检查设备可用性
        available_devices = self.core.available_devices
        logger.info(f"可用设备: {available_devices}")

        if self.device not in available_devices:
            logger.warning(f"设备 {self.device} 不可用，切换到 CPU")
            self.device = "CPU"

        # 编译模型
        logger.info(f"正在编译模型到设备: {self.device}")
        self.compiled_model = self.core.compile_model(model, self.device)

        logger.info("模型加载完成")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        预处理输入图像

        Args:
            image: 输入图像 (BGR格式)

        Returns:
            预处理后的图像张量
        """
        if self.input_shape is None:
            raise RuntimeError("模型未正确加载")

        # 获取模型输入尺寸
        if len(self.input_shape) == 4:
            _, _, input_h, input_w = self.input_shape
        else:
            raise ValueError(f"不支持的输入形状: {self.input_shape}")

        # 保存原始尺寸用于后处理
        self.orig_h, self.orig_w = image.shape[:2]

        # 调整图像大小
        resized = cv2.resize(image, (input_w, input_h))

        # 转换为RGB并归一化
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0

        # 转换为模型输入格式 (1, 3, H, W)
        input_tensor = np.transpose(normalized, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, axis=0)

        return input_tensor

    def postprocess(
        self,
        outputs: np.ndarray,
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.4,
    ) -> List[Dict[str, Any]]:
        """
        后处理模型输出

        Args:
            outputs: 模型输出
            conf_threshold: 置信度阈值
            nms_threshold: NMS阈值

        Returns:
            检测结果列表
        """
        if self.input_shape is None:
            raise RuntimeError("模型未正确加载")

        # 获取模型输入尺寸
        if len(self.input_shape) == 4:
            _, _, input_h, input_w = self.input_shape
        else:
            raise ValueError(f"不支持的输入形状: {self.input_shape}")

        # 计算缩放比例
        scale_x = self.orig_w / input_w
        scale_y = self.orig_h / input_h

        detections = []

        # 处理模型输出维度
        logger.debug(f"原始输出形状: {outputs.shape}")

        # YOLOv8输出格式处理
        if len(outputs.shape) == 3:
            # 输出格式: [batch_size, num_features, num_detections]
            # 例如: [1, 84, 8400] -> [84, 8400]
            if outputs.shape[0] == 1:
                outputs = outputs[0]  # 安全地移除batch维度
                logger.debug(f"移除batch维度后: {outputs.shape}")
            else:
                logger.warning(f"意外的batch大小: {outputs.shape[0]}，使用第一个batch")
                outputs = outputs[0]
        elif len(outputs.shape) == 2:
            # 已经是2D格式，无需处理
            logger.debug("输出已经是2D格式")
        else:
            raise ValueError(f"不支持的输出形状: {outputs.shape}")

        # 转置输出格式以便处理
        if outputs.shape[0] == 84:  # [84, 8400] -> [8400, 84]
            outputs = outputs.T
            logger.debug(f"转置后形状: {outputs.shape}")

        logger.debug(f"最终处理形状: {outputs.shape}")

        # 确保输出格式正确
        if len(outputs.shape) != 2:
            raise ValueError(f"处理后的输出应该是2D，实际: {outputs.shape}")

        num_detections, num_features = outputs.shape
        if num_features < 84:  # 至少需要4个坐标 + 80个类别
            logger.warning(f"特征数量异常: {num_features}，可能影响检测精度")

        for detection in outputs:
            # 提取坐标、置信度和类别分数
            x_center, y_center, width, height = detection[:4]
            scores = detection[4:]

            # 找到最高分数的类别
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence < conf_threshold:
                continue

            # 转换为实际坐标
            x1 = int((x_center - width / 2) * scale_x)
            y1 = int((y_center - height / 2) * scale_y)
            x2 = int((x_center + width / 2) * scale_x)
            y2 = int((y_center + height / 2) * scale_y)

            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(confidence),
                    "class_id": int(class_id),
                    "class_name": (
                        self.class_names[class_id]
                        if class_id < len(self.class_names)
                        else f"class_{class_id}"
                    ),
                }
            )

        # 应用NMS
        if detections:
            detections = self._apply_nms(detections, nms_threshold)

        return detections

    def _apply_nms(
        self, detections: List[Dict[str, Any]], nms_threshold: float
    ) -> List[Dict[str, Any]]:
        """应用非极大值抑制"""
        if not detections:
            return []

        # 转换为OpenCV NMS格式
        boxes = []
        scores = []

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            boxes.append([x1, y1, x2 - x1, y2 - y1])  # 转换为 [x, y, w, h]
            scores.append(det["confidence"])

        boxes = np.array(boxes, dtype=np.float32)
        scores = np.array(scores, dtype=np.float32)

        # 应用NMS
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.5, nms_threshold)

        if len(indices) > 0:
            # 处理不同版本OpenCV的返回格式
            if isinstance(indices, np.ndarray):
                if indices.ndim == 2:
                    indices = indices.flatten()
                indices_list = indices.tolist()
            else:
                indices_list = indices

            return [detections[i] for i in indices_list]

        return []

    def infer(
        self, image: np.ndarray, conf_threshold: float = 0.5, nms_threshold: float = 0.4
    ) -> List[Dict[str, Any]]:
        """
        执行推理

        Args:
            image: 输入图像
            conf_threshold: 置信度阈值
            nms_threshold: NMS阈值

        Returns:
            检测结果列表
        """
        if self.compiled_model is None:
            raise RuntimeError("模型未正确编译")

        # 预处理
        input_tensor = self.preprocess(image)

        # 推理
        start_time = time.time()
        outputs = self.compiled_model([input_tensor])
        inference_time = time.time() - start_time

        # 获取输出
        output = list(outputs.values())[0]

        # 后处理
        detections = self.postprocess(output, conf_threshold, nms_threshold)

        logger.info(f"推理时间: {inference_time:.3f}s, 检测到 {len(detections)} 个目标")

        return detections

    def draw_detections(
        self, image: np.ndarray, detections: List[Dict[str, Any]]
    ) -> np.ndarray:
        """
        在图像上绘制检测结果

        Args:
            image: 输入图像
            detections: 检测结果列表

        Returns:
            绘制了检测框的图像
        """
        result_image = image.copy()

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            confidence = det["confidence"]
            class_name = det["class_name"]

            # 绘制边界框
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # 绘制标签
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(
                result_image,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                (0, 255, 0),
                -1,
            )
            cv2.putText(
                result_image,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2,
            )

        return result_image


def main() -> int:
    parser = argparse.ArgumentParser(description="NPU YOLO推理")
    parser.add_argument("--model", type=str, required=True, help="ONNX模型文件路径")
    parser.add_argument(
        "--input", type=str, help="输入图像/视频文件路径 (可选，不提供则使用摄像头)"
    )
    parser.add_argument("--output", type=str, help="输出文件路径")
    parser.add_argument(
        "--device", type=str, default="NPU", help="推理设备 (NPU/CPU/GPU)"
    )
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--nms", type=float, default=0.4, help="NMS阈值")
    parser.add_argument("--show", action="store_true", help="显示结果")
    parser.add_argument("--debug", action="store_true", help="启用详细日志")

    args = parser.parse_args()

    # 设置日志级别
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("启用详细日志模式")

    try:
        # 初始化推理器
        inferencer = NPUYOLOInference(args.model, args.device)

        if args.input:
            # 处理图像或视频文件
            if args.input.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                # 处理图像
                image = cv2.imread(args.input)
                if image is None:
                    raise ValueError(f"无法读取图像: {args.input}")

                detections = inferencer.infer(image, args.conf, args.nms)
                result_image = inferencer.draw_detections(image, detections)

                if args.output:
                    cv2.imwrite(args.output, result_image)
                    logger.info(f"结果已保存到: {args.output}")

                if args.show:
                    cv2.imshow("检测结果", result_image)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()

            else:
                # 处理视频
                cap = cv2.VideoCapture(args.input)
                if not cap.isOpened():
                    raise ValueError(f"无法打开视频: {args.input}")

                fps = int(cap.get(cv2.CAP_PROP_FPS))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                out = None
                if args.output:
                    # 使用更兼容的方式创建VideoWriter
                    fourcc = cv2.VideoWriter.fourcc(*"mp4v")  # type: ignore
                    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

                frame_count = 0
                total_time = 0

                try:
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break

                        start_time = time.time()
                        detections = inferencer.infer(frame, args.conf, args.nms)
                        result_frame = inferencer.draw_detections(frame, detections)
                        process_time = time.time() - start_time

                        frame_count += 1
                        total_time += process_time

                        if out is not None:
                            out.write(result_frame)

                        if args.show:
                            # 显示FPS
                            fps_text = f"FPS: {1/process_time:.1f}"
                            cv2.putText(
                                result_frame,
                                fps_text,
                                (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (0, 255, 0),
                                2,
                            )

                            cv2.imshow("检测结果", result_frame)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                break
                finally:
                    cap.release()
                    if out is not None:
                        out.release()
                    cv2.destroyAllWindows()

                avg_fps = frame_count / total_time if total_time > 0 else 0
                logger.info(f"处理完成，平均FPS: {avg_fps:.2f}")

        else:
            # 使用摄像头
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise ValueError("无法打开摄像头")

            logger.info("开始摄像头推理，按 'q' 键退出")

            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    start_time = time.time()
                    detections = inferencer.infer(frame, args.conf, args.nms)
                    result_frame = inferencer.draw_detections(frame, detections)
                    process_time = time.time() - start_time

                    # 显示FPS
                    fps_text = (
                        f"FPS: {1/process_time:.1f}" if process_time > 0 else "FPS: N/A"
                    )
                    cv2.putText(
                        result_frame,
                        fps_text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )

                    cv2.imshow("NPU YOLO推理", result_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            finally:
                cap.release()
                cv2.destroyAllWindows()

    except Exception as e:
        logger.error(f"错误: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
