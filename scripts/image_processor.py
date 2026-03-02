"""
图像预处理模块：负责图像读取、类型转换和对比度增强
"""
import cv2
import numpy as np


def load_and_preprocess_image(image_path):
    """
    加载并预处理图像

    Args:
        image_path: 图像文件路径

    Returns:
        image_enhanced: 增强后的RGB图像

    Raises:
        ValueError: 图像加载失败
    """
    # 读取图像
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"无法加载图像: {image_path}")

    # uint16转uint8
    if image.dtype == np.uint16:
        image = (image / 256).astype(np.uint8)

    # CLAHE对比度增强
    if len(image.shape) == 2 or image.shape[-1] == 1:
        # 单通道图像
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image_enhanced = clahe.apply(image)
        image_enhanced = cv2.cvtColor(image_enhanced, cv2.COLOR_GRAY2RGB)
    else:
        # 彩色图像：LAB空间增强L通道
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        lab_enhanced = cv2.merge((l_enhanced, a, b))
        image_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)

    return image_enhanced
