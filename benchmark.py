#!/usr/bin/env python3
"""
NPU推理性能基准测试脚本
"""

import argparse
import time
import logging
import statistics
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

from main import NPUYOLOInference

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_dummy_image(width: int = 640, height: int = 640) -> np.ndarray:
    """创建用于测试的虚拟图像"""
    image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    return image


def benchmark_inference(
    model_path: str,
    device: str = "NPU",
    num_warmup: int = 10,
    num_runs: int = 100,
    input_size: tuple = (640, 640),
) -> Dict[str, Any]:
    """
    执行推理性能基准测试

    Args:
        model_path: ONNX模型文件路径
        device: 推理设备
        num_warmup: 预热次数
        num_runs: 测试次数
        input_size: 输入图像尺寸 (width, height)

    Returns:
        基准测试结果
    """
    logger.info(f"开始基准测试: {model_path}")
    logger.info(f"设备: {device}")
    logger.info(f"预热次数: {num_warmup}")
    logger.info(f"测试次数: {num_runs}")
    logger.info(f"输入尺寸: {input_size}")

    # 初始化推理器
    inferencer = NPUYOLOInference(model_path, device)

    # 创建测试图像
    width, height = input_size
    test_image = create_dummy_image(width, height)

    logger.info("开始预热...")
    # 预热
    for i in range(num_warmup):
        _ = inferencer.infer(test_image)
        if (i + 1) % 5 == 0:
            logger.info(f"预热进度: {i + 1}/{num_warmup}")

    logger.info("开始性能测试...")
    # 性能测试
    times: List[float] = []
    for i in range(num_runs):
        start_time = time.perf_counter()
        _ = inferencer.infer(test_image)
        end_time = time.perf_counter()

        inference_time = end_time - start_time
        times.append(inference_time)

        if (i + 1) % 10 == 0:
            logger.info(f"测试进度: {i + 1}/{num_runs}")

    # 计算统计信息
    avg_time = statistics.mean(times)
    min_time = min(times)
    max_time = max(times)
    median_time = statistics.median(times)
    std_time = statistics.stdev(times) if len(times) > 1 else 0

    # 计算FPS
    avg_fps = 1.0 / avg_time
    min_fps = 1.0 / max_time  # 最小FPS对应最大时间
    max_fps = 1.0 / min_time  # 最大FPS对应最小时间

    results = {
        "device": device,
        "model_path": model_path,
        "input_size": input_size,
        "num_runs": num_runs,
        "avg_time_ms": avg_time * 1000,
        "min_time_ms": min_time * 1000,
        "max_time_ms": max_time * 1000,
        "median_time_ms": median_time * 1000,
        "std_time_ms": std_time * 1000,
        "avg_fps": avg_fps,
        "min_fps": min_fps,
        "max_fps": max_fps,
        "times": times,
    }

    return results


def print_results(results: Dict[str, Any]) -> None:
    """打印基准测试结果"""
    print("\\n" + "=" * 60)
    print("基准测试结果")
    print("=" * 60)
    print(f"模型路径: {results['model_path']}")
    print(f"设备: {results['device']}")
    print(f"输入尺寸: {results['input_size']}")
    print(f"测试次数: {results['num_runs']}")
    print()
    print("推理时间 (毫秒):")
    print(f"  平均值: {results['avg_time_ms']:.2f}")
    print(f"  最小值: {results['min_time_ms']:.2f}")
    print(f"  最大值: {results['max_time_ms']:.2f}")
    print(f"  中位数: {results['median_time_ms']:.2f}")
    print(f"  标准差: {results['std_time_ms']:.2f}")
    print()
    print("FPS:")
    print(f"  平均值: {results['avg_fps']:.1f}")
    print(f"  最小值: {results['min_fps']:.1f}")
    print(f"  最大值: {results['max_fps']:.1f}")
    print("=" * 60)


def compare_devices(
    model_path: str,
    devices: List[str],
    num_warmup: int = 10,
    num_runs: int = 100,
    input_size: tuple = (640, 640),
) -> Dict[str, Dict[str, Any]]:
    """
    比较不同设备的推理性能

    Args:
        model_path: ONNX模型文件路径
        devices: 要测试的设备列表
        num_warmup: 预热次数
        num_runs: 测试次数
        input_size: 输入图像尺寸

    Returns:
        各设备的基准测试结果
    """
    results = {}

    for device in devices:
        try:
            logger.info(f"\\n测试设备: {device}")
            device_results = benchmark_inference(
                model_path, device, num_warmup, num_runs, input_size
            )
            results[device] = device_results
            print_results(device_results)

        except Exception as e:
            logger.error(f"设备 {device} 测试失败: {e}")
            continue

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="NPU推理性能基准测试")
    parser.add_argument("--model", type=str, required=True, help="ONNX模型文件路径")
    parser.add_argument("--device", type=str, default="NPU", help="推理设备")
    parser.add_argument("--devices", type=str, nargs="+", help="要比较的设备列表")
    parser.add_argument("--warmup", type=int, default=10, help="预热次数")
    parser.add_argument("--runs", type=int, default=100, help="测试次数")
    parser.add_argument(
        "--size", type=int, nargs=2, default=[640, 640], help="输入图像尺寸 (宽度 高度)"
    )
    parser.add_argument("--output", type=str, help="结果保存文件路径 (JSON格式)")

    args = parser.parse_args()

    try:
        model_path = Path(args.model)
        if not model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        input_size = tuple(args.size)

        if args.devices:
            # 比较多个设备
            results = compare_devices(
                str(model_path), args.devices, args.warmup, args.runs, input_size
            )

            # 打印比较结果
            print("\\n" + "=" * 80)
            print("设备性能比较")
            print("=" * 80)
            print(
                f"{'设备':<10} {'平均FPS':<12} {'平均时间(ms)':<15} {'最小时间(ms)':<15}"
            )
            print("-" * 80)

            for device, result in results.items():
                print(
                    f"{device:<10} {result['avg_fps']:<12.1f} "
                    f"{result['avg_time_ms']:<15.2f} {result['min_time_ms']:<15.2f}"
                )

        else:
            # 单设备测试
            results = benchmark_inference(
                str(model_path), args.device, args.warmup, args.runs, input_size
            )
            print_results(results)

        # 保存结果到文件
        if args.output:
            import json

            output_path = Path(args.output)
            with open(output_path, "w", encoding="utf-8") as f:
                # 移除不能序列化的数据
                if isinstance(results, dict) and "times" in results:
                    results_copy = results.copy()
                    results_copy.pop("times", None)
                    json.dump(results_copy, f, indent=2, ensure_ascii=False)
                else:
                    # 多设备比较结果
                    results_copy = {}
                    for device, result in results.items():
                        device_result = result.copy()
                        device_result.pop("times", None)
                        results_copy[device] = device_result
                    json.dump(results_copy, f, indent=2, ensure_ascii=False)

            logger.info(f"结果已保存到: {output_path}")

        return 0

    except Exception as e:
        logger.error(f"基准测试失败: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
