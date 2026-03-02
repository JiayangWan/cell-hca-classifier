"""
SAM分割模块：使用Segment Anything Model进行细胞分割
"""
import torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from .config import SAM_MODEL_TYPE, SAM_CHECKPOINT_PATH, SAM_PARAMS
import os


def initialize_sam_model():
    """
    初始化SAM模型

    Returns:
        mask_generator: SAM自动mask生成器

    Raises:
        FileNotFoundError: 模型权重文件不存在
    """
    if not os.path.exists(SAM_CHECKPOINT_PATH):
        raise FileNotFoundError(f"模型权重文件不存在: {SAM_CHECKPOINT_PATH}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT_PATH)
    sam.to(device)

    mask_generator = SamAutomaticMaskGenerator(sam, **SAM_PARAMS)
    return mask_generator


def generate_masks(mask_generator, image_enhanced):
    """
    生成图像的分割masks

    Args:
        mask_generator: SAM mask生成器
 ge_enhanced: 预处理后的图像

    Returns:
        masks: 分割结果列表
    """
    print("正在生成mask...")
    masks = mask_generator.generate(image_enhanced)
    print(f"共生成 {len(masks)} 个mask")
    return masks
