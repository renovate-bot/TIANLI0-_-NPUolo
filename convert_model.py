#!/usr/bin/env python3
"""
将YOLO模型转换为ONNX格式的工具脚本
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Tuple, Union

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_dependencies():
    """检查转换所需的依赖"""
    missing_deps = []

    try:
        import onnx

        # onnx使用version属性而不是__version__
        version = getattr(onnx, "version", getattr(onnx, "__version__", "unknown"))
        logger.info(f"✓ onnx version: {version}")
    except ImportError:
        missing_deps.append("onnx")

    try:
        import onnxruntime

        logger.info(f"✓ onnxruntime version: {onnxruntime.__version__}")
    except ImportError:
        missing_deps.append("onnxruntime")

    try:
        import onnxslim

        # onnxslim可能没有版本属性
        version = getattr(onnxslim, "__version__", "unknown")
        logger.info(f"✓ onnxslim version: {version}")
    except ImportError:
        missing_deps.append("onnxslim")

    try:
        # 使用importlib检查而不是直接导入，避免未安装时的错误
        import importlib.util

        spec = importlib.util.find_spec("ultralytics")
        if spec is not None:
            logger.info("✓ ultralytics available")
        else:
            missing_deps.append("ultralytics")
    except ImportError:
        missing_deps.append("ultralytics")

    if missing_deps:
        logger.error(f"缺少依赖包: {', '.join(missing_deps)}")
        logger.error("请运行以下命令安装缺少的依赖:")
        logger.error("pip install onnx onnxruntime onnxslim")
        logger.error("或者:")
        logger.error("uv pip install onnx onnxruntime onnxslim")
        return False

    return True


def convert_yolo_to_onnx(
    model_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    input_size: Tuple[int, int] = (640, 640),
    opset_version: int = 11,
    simplify: bool = True,
    dynamic: bool = False,
) -> str:
    """
    将YOLO模型转换为ONNX格式

    Args:
        model_path: 输入模型路径 (.pt文件)
        output_path: 输出ONNX文件路径
        input_size: 输入图像尺寸 (height, width)
        opset_version: ONNX操作集版本
        simplify: 是否简化模型
        dynamic: 是否使用动态输入尺寸

    Returns:
        输出ONNX文件路径
    """
    model_path_obj = Path(model_path)
    if not model_path_obj.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path_obj}")

    if output_path is None:
        output_path_obj = model_path_obj.with_suffix(".onnx")
    else:
        output_path_obj = Path(output_path)

    logger.info(f"正在加载YOLO模型: {model_path_obj}")

    # 在需要时导入YOLO，避免循环导入问题
    from ultralytics import YOLO

    model = YOLO(str(model_path_obj))

    logger.info("开始转换模型到ONNX格式...")
    logger.info(f"输入尺寸: {input_size}")
    logger.info(f"ONNX操作集版本: {opset_version}")
    logger.info(f"动态输入: {dynamic}")

    try:
        # 执行转换
        success = model.export(
            format="onnx",
            imgsz=input_size,
            opset=opset_version,
            simplify=simplify,
            dynamic=dynamic,
        )

        if success:
            # 查找生成的ONNX文件
            onnx_path = model_path_obj.with_suffix(".onnx")
            if onnx_path.exists():
                if str(onnx_path) != str(output_path_obj):
                    onnx_path.rename(output_path_obj)
                logger.info(f"转换成功! ONNX模型保存到: {output_path_obj}")
                return str(output_path_obj)
            else:
                raise RuntimeError("转换完成但找不到输出文件")
        else:
            raise RuntimeError("模型转换失败")

    except Exception as e:
        logger.error(f"转换过程中出现错误: {e}")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="将YOLO模型转换为ONNX格式")
    parser.add_argument("input", type=str, help="输入模型路径 (.pt文件)")
    parser.add_argument("-o", "--output", type=str, help="输出ONNX文件路径")
    parser.add_argument(
        "--size", type=int, nargs=2, default=[640, 640], help="输入图像尺寸 (高度 宽度)"
    )
    parser.add_argument("--opset", type=int, default=11, help="ONNX操作集版本")
    parser.add_argument("--no-simplify", action="store_true", help="不简化模型")
    parser.add_argument("--dynamic", action="store_true", help="使用动态输入尺寸")

    args = parser.parse_args()

    # 首先检查依赖
    logger.info("检查依赖包...")
    if not check_dependencies():
        return 1

    try:
        output_path = convert_yolo_to_onnx(
            model_path=args.input,
            output_path=args.output,
            input_size=tuple(args.size),
            opset_version=args.opset,
            simplify=not args.no_simplify,
            dynamic=args.dynamic,
        )

        logger.info("转换完成!")
        logger.info("可以使用以下命令进行推理:")
        logger.info(
            f"python main.py --model {output_path} --input <image_or_video> --show"
        )

        return 0

    except Exception as e:
        logger.error(f"转换失败: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
