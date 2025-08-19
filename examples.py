#!/usr/bin/env python3
"""
NPUolo使用示例脚本
演示如何使用NPUolo进行YOLO推理
"""

import logging
from pathlib import Path

import cv2
import numpy as np

from main import NPUYOLOInference

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_image_inference():
    """图像推理示例"""
    print("=" * 50)
    print("图像推理示例")
    print("=" * 50)

    # 模型路径 (请替换为你的模型路径)
    model_path = "yolov8n.onnx"

    # 检查模型文件是否存在
    if not Path(model_path).exists():
        print(f"模型文件不存在: {model_path}")
        print("请先使用以下命令转换模型:")
        print(f"python convert_model.py yolov8n.pt --output {model_path}")
        return

    try:
        # 初始化推理器
        print("正在初始化NPU推理器...")
        inferencer = NPUYOLOInference(model_path, device="NPU")

        # 创建测试图像 (也可以使用 cv2.imread("image.jpg"))
        print("创建测试图像...")
        test_image = create_test_image()

        # 执行推理
        print("执行推理...")
        detections = inferencer.infer(test_image, conf_threshold=0.5, nms_threshold=0.4)

        # 打印检测结果
        print(f"检测到 {len(detections)} 个目标:")
        for i, det in enumerate(detections):
            bbox = det["bbox"]
            conf = det["confidence"]
            class_name = det["class_name"]
            print(
                f"  {i+1}. {class_name} (置信度: {conf:.2f}) "
                f"位置: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]"
            )

        # 绘制检测结果
        result_image = inferencer.draw_detections(test_image, detections)

        # 保存结果
        output_path = "detection_result.jpg"
        cv2.imwrite(output_path, result_image)
        print(f"检测结果已保存到: {output_path}")

        # 显示结果 (可选)
        # cv2.imshow("检测结果", result_image)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

    except Exception as e:
        print(f"推理失败: {e}")


def example_webcam_inference():
    """摄像头推理示例"""
    print("=" * 50)
    print("摄像头推理示例")
    print("=" * 50)

    # 模型路径
    model_path = "yolov8n.onnx"

    # 检查模型文件是否存在
    if not Path(model_path).exists():
        print(f"模型文件不存在: {model_path}")
        print("请先使用以下命令转换模型:")
        print(f"python convert_model.py yolov8n.pt --output {model_path}")
        return

    try:
        # 初始化推理器
        print("正在初始化NPU推理器...")
        inferencer = NPUYOLOInference(model_path, device="NPU")

        # 打开摄像头
        print("正在打开摄像头...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("无法打开摄像头")
            return

        print("开始实时推理，按 'q' 键退出...")

        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("无法读取摄像头帧")
                break

            # 执行推理
            detections = inferencer.infer(frame, conf_threshold=0.5, nms_threshold=0.4)

            # 绘制检测结果
            result_frame = inferencer.draw_detections(frame, detections)

            # 显示帧数和检测数量
            frame_count += 1
            info_text = f"Frame: {frame_count}, Objects: {len(detections)}"
            cv2.putText(
                result_frame,
                info_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            # 显示结果
            cv2.imshow("NPU YOLO实时推理 (按q退出)", result_frame)

            # 检查退出键
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # 清理资源
        cap.release()
        cv2.destroyAllWindows()
        print("摄像头推理结束")

    except Exception as e:
        print(f"摄像头推理失败: {e}")


def example_performance_test():
    """性能测试示例"""
    print("=" * 50)
    print("性能测试示例")
    print("=" * 50)

    # 模型路径
    model_path = "yolov8n.onnx"

    # 检查模型文件是否存在
    if not Path(model_path).exists():
        print(f"模型文件不存在: {model_path}")
        print("请先使用以下命令转换模型:")
        print(f"python convert_model.py yolov8n.pt --output {model_path}")
        return

    try:
        import time

        # 初始化推理器
        print("正在初始化NPU推理器...")
        inferencer = NPUYOLOInference(model_path, device="NPU")

        # 创建测试图像
        test_image = create_test_image()

        # 预热
        print("预热中...")
        for _ in range(10):
            _ = inferencer.infer(test_image)

        # 性能测试
        print("开始性能测试...")
        num_runs = 50
        times = []

        for i in range(num_runs):
            start_time = time.perf_counter()
            _ = inferencer.infer(test_image)
            end_time = time.perf_counter()

            inference_time = end_time - start_time
            times.append(inference_time)

            if (i + 1) % 10 == 0:
                print(f"完成 {i + 1}/{num_runs} 次测试")

        # 计算统计信息
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        avg_fps = 1.0 / avg_time

        print("\\n性能测试结果:")
        print(f"  测试次数: {num_runs}")
        print(f"  平均推理时间: {avg_time*1000:.2f} ms")
        print(f"  最快推理时间: {min_time*1000:.2f} ms")
        print(f"  最慢推理时间: {max_time*1000:.2f} ms")
        print(f"  平均FPS: {avg_fps:.1f}")

    except Exception as e:
        print(f"性能测试失败: {e}")


def create_test_image(width=640, height=640):
    """创建测试图像"""
    # 创建随机颜色背景
    image = np.random.randint(50, 200, (height, width, 3), dtype=np.uint8)

    # 添加一些简单的几何形状作为"目标"
    # 矩形
    cv2.rectangle(image, (100, 100), (200, 200), (255, 0, 0), -1)
    cv2.rectangle(image, (300, 150), (450, 300), (0, 255, 0), -1)

    # 圆形
    cv2.circle(image, (500, 400), 50, (0, 0, 255), -1)
    cv2.circle(image, (150, 450), 30, (255, 255, 0), -1)

    # 添加一些文字
    cv2.putText(
        image, "NPUolo Test", (200, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
    )

    return image


def main():
    """主函数"""
    print("NPUolo 使用示例")
    print("请选择要运行的示例:")
    print("1. 图像推理示例")
    print("2. 摄像头推理示例")
    print("3. 性能测试示例")
    print("4. 运行所有示例")

    try:
        choice = input("请输入选择 (1-4): ").strip()

        if choice == "1":
            example_image_inference()
        elif choice == "2":
            example_webcam_inference()
        elif choice == "3":
            example_performance_test()
        elif choice == "4":
            example_image_inference()
            print("\\n")
            example_performance_test()
        else:
            print("无效选择")

    except KeyboardInterrupt:
        print("\\n用户中断执行")
    except Exception as e:
        print(f"执行失败: {e}")


if __name__ == "__main__":
    main()
