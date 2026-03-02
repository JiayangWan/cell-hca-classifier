"""
主特征提取接口：整合所有模块，提供统一的特征提取函数
"""
from .image_processor import load_and_preprocess_image
from .sam_segmentation import initialize_sam_model, generate_masks
from .feature_extractor import filter_and_extract_morphology, compute_spatial_features


# 全局变量：缓存SAM模型，避免重复加载
_mask_generator = None


def feature_extra(tif_path1, tif_path2):
    """
    从两个通道的TIF图像中提取细胞特征

    Args:
        tif_path1: 第一个通道图像路径
        tif_path2: 第二个通道图像路径

    Returns:
        records: 特征字典列表
    """
    global _mask_generator

    # 初始化SAM模型（仅首次调用时加载）
    if _mask_generator is None:
        _mask_generator = initialize_sam_model()

    # 加载并预处理图像
    image_enhanced = load_and_preprocess_image(tif_path1)
    image_w2_enhanced = load_and_preprocess_image(tif_path2)

    # 生成分割masks
    masks = generate_masks(_mask_generator, image_enhanced)

    # 提取形态学特征
    filename = tif_path1.split('/')[-1]
    temp_records, centroids = filter_and_extract_morphology(masks, image_enhanced, filename)

    # 计算空间分布特征
    records = compute_spatial_features(temp_records, centroids)

    return records
