"""
配置文件：统一管理SAM模型路径和参数
"""
import os

# SAM模型配置
SAM_MODEL_TYPE = "vit_h"
SAM_CHECKPOINT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "sam_vit_h_4b8939.pth")

# SAM分割参数
SAM_PARAMS = {
    "points_per_side": 128,
    "pred_iou_thresh": 0.88,
    "stability_score_thresh": 0.95,
    "crop_n_layers": 1,
    "crop_n_points_downscale_factor": 2,
    "min_mask_region_area": 50,
}

# 特征提取参数
FEATURE_PARAMS = {
    "K": 10,  # 最近K个邻居
    "thresholds": [20, 50, 100],  # 距离阈值
}

# 过滤参数
FILTER_PARAMS = {
    "min_area": 100,
    "max_area": 1000,
    "min_circularity": 0.8,
    "max_eccentricity": 0.8,
    "min_brightness": 95,
}
