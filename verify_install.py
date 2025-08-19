#!/usr/bin/env python3
"""
NPUolo安装验证脚本
检查所有依赖是否正确安装并可以使用
"""

import sys
import logging
from pathlib import Path

# 配置日志
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def check_python_version():
    """检查Python版本"""
    print("检查Python版本...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✓ Python版本: {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"✗ Python版本过低: {version.major}.{version.minor}.{version.micro}")
        print("  需要Python 3.8或更高版本")
        return False


def check_imports():
    """检查必要的包导入"""
    print("\\n检查依赖包...")

    packages = [
        ("numpy", "np"),
        ("cv2", "cv2"),
        ("openvino", "ov"),
        ("ultralytics", "ultralytics"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
    ]

    failed_imports = []

    for package_name, import_name in packages:
        try:
            module = __import__(import_name)
            version = getattr(module, "__version__", "unknown")
            print(f"✓ {package_name}: {version}")
        except ImportError as e:
            print(f"✗ {package_name}: 导入失败 - {e}")
            failed_imports.append(package_name)
        except Exception as e:
            print(f"✗ {package_name}: 其他错误 - {e}")
            failed_imports.append(package_name)

    if failed_imports:
        print(f"\\n缺失的包: {', '.join(failed_imports)}")
        print("请运行以下命令安装:")
        print("  pip install -r requirements.txt")
        return False

    return True


def check_openvino_devices():
    """检查OpenVINO可用设备"""
    print("\\n检查OpenVINO设备...")

    try:
        import openvino as ov

        core = ov.Core()
        available_devices = core.available_devices

        print(f"可用设备: {available_devices}")

        # 检查关键设备
        devices_status = {}
        for device in ["CPU", "NPU", "GPU"]:
            if device in available_devices:
                print(f"✓ {device}: 可用")
                devices_status[device] = True
            else:
                print(f"✗ {device}: 不可用")
                devices_status[device] = False

        if devices_status.get("NPU", False):
            print("\\n✓ NPU设备可用，可以进行NPU推理")
        else:
            print("\\n⚠ NPU设备不可用，将使用CPU进行推理")
            print("  请检查:")
            print("  1. 是否使用支持NPU的Intel处理器")
            print("  2. 是否安装了正确的NPU驱动程序")
            print("  3. OpenVINO版本是否支持NPU")

        return True

    except Exception as e:
        print(f"✗ OpenVINO设备检查失败: {e}")
        return False


def check_main_module():
    """检查主模块是否可以导入"""
    print("\\n检查主模块...")

    try:
        # 导入但不分配给变量，避免unused import警告
        __import__("main")
        print("✓ 主推理类导入成功")
        return True
    except Exception as e:
        print(f"✗ 主推理类导入失败: {e}")
        return False


def check_project_structure():
    """检查项目文件结构"""
    print("\\n检查项目文件...")

    required_files = [
        "main.py",
        "convert_model.py",
        "benchmark.py",
        "examples.py",
        "config.py",
        "requirements.txt",
        "README.md",
        "pyproject.toml",
    ]

    missing_files = []

    for file_name in required_files:
        file_path = Path(file_name)
        if file_path.exists():
            print(f"✓ {file_name}")
        else:
            print(f"✗ {file_name}: 文件不存在")
            missing_files.append(file_name)

    if missing_files:
        print(f"\\n缺失文件: {', '.join(missing_files)}")
        return False

    return True


def run_simple_test():
    """运行简单功能测试"""
    print("\\n运行简单功能测试...")

    try:
        import numpy as np
        import cv2

        # 创建测试图像
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        print("✓ 测试图像创建成功")

        # 测试OpenCV基本功能
        _ = cv2.resize(test_image, (320, 320))
        print("✓ OpenCV图像处理成功")

        # 如果有模型文件，尝试加载
        model_files = list(Path(".").glob("*.onnx"))
        if model_files:
            print(f"发现ONNX模型文件: {[str(f) for f in model_files]}")

            # 尝试用第一个模型进行测试
            try:
                from main import NPUYOLOInference

                inferencer = NPUYOLOInference(str(model_files[0]))
                print("✓ 模型加载成功")

                # 快速推理测试
                detections = inferencer.infer(test_image)
                print(f"✓ 推理测试成功，检测到 {len(detections)} 个目标")

            except Exception as e:
                print(f"⚠ 模型测试失败: {e}")
        else:
            print("⚠ 未发现ONNX模型文件")
            print("  可以使用 convert_model.py 转换YOLO模型")

        return True

    except Exception as e:
        print(f"✗ 功能测试失败: {e}")
        return False


def main():
    """主函数"""
    print("NPUolo 安装验证")
    print("=" * 50)

    checks = [
        ("Python版本", check_python_version),
        ("依赖包", check_imports),
        ("OpenVINO设备", check_openvino_devices),
        ("项目文件", check_project_structure),
        ("主模块", check_main_module),
        ("功能测试", run_simple_test),
    ]

    passed_checks = 0
    total_checks = len(checks)

    for check_name, check_function in checks:
        try:
            if check_function():
                passed_checks += 1
        except Exception as e:
            print(f"✗ {check_name}检查异常: {e}")

    print("\\n" + "=" * 50)
    print(f"验证结果: {passed_checks}/{total_checks} 项检查通过")

    if passed_checks == total_checks:
        print("\\n🎉 NPUolo安装验证通过！")
        print("\\n可以开始使用NPUolo进行推理:")
        print("  1. 转换模型: python convert_model.py model.pt")
        print(
            "  2. 图像推理: python main.py --model model.onnx --input image.jpg --show"
        )
        print("  3. 性能测试: python benchmark.py --model model.onnx")
        print("  4. 运行示例: python examples.py")
    elif passed_checks >= total_checks - 2:
        print("\\n⚠ NPUolo基本可用，但存在一些问题")
        print("请查看上述错误信息并根据提示进行修复")
    else:
        print("\\n❌ NPUolo安装存在严重问题")
        print("请检查依赖安装和环境配置")

    return 0 if passed_checks == total_checks else 1


if __name__ == "__main__":
    sys.exit(main())
