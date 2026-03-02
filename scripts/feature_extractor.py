"""
特征提取模块：从分割的细胞区域提取形态学和空间分布特征
"""
import numpy as np
import cv2
from skimage import measure, morphology
from scipy.spatial.distance import cdist
from tqdm import tqdm
from .config import FILTER_PARAMS, FEATURE_PARAMS


def filter_and_extract_morphology(masks, image_enhanced, filename):
    """
    过滤masks并提取形态学特征

    Args:
        masks: SAM生成的mask列表
        image_enhanced: 增强后的图像
        filename: 图像文件名

    Returns:
        temp_records: 形态学特征列表
        centroids: 质心坐标列表
    """
    gray_enhanced = cv2.cvtColor(image_enhanced, cv2.COLOR_RGB2GRAY)
    temp_records = []
    centroids = []

    for mask_dict in tqdm(masks, desc="提取特征"):
        mask_bool = mask_dict['segmentation']

        # 面积过滤
        if mask_dict['area'] > FILTER_PARAMS['max_area'] or mask_dict['area'] < FILTER_PARAMS['min_area']:
            continue

        lbl = morphology.label(mask_bool)
        props = measure.regionprops(lbl)[0]

        # 形态学特征
        area = props.area
        perimeter = props.perimeter
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        smoothness = (perimeter ** 2) / (4 * np.pi * area) if area > 0 else 0
        solidity = props.solidity
        major = props.major_axis_length
        minor = props.minor_axis_length
        aspect_ratio = major / minor if minor > 0 else 0
        eccentricity = props.eccentricity

        # 形状过滤
        if circularity < FILTER_PARAMS['min_circularity']:
            continue
        if eccentricity > FILTER_PARAMS['max_eccentricity']:
            continue

        # 亮度过滤
        mean_brightness = gray_enhanced[mask_bool].mean()
        if mean_brightness < FILTER_PARAMS['min_brightness']:
            continue

        # 记录质心
        centroid = props.centroid
        centroids.append(centroid)

        # 记录形态学特征
        temp_records.append({
            'filename': filename,
            'area': area,
            'perimeter': perimeter,
            'circularity': circularity,
            'smoothness': smoothness,
            'solidity': solidity,
            'aspect_ratio': aspect_ratio,
            'eccentricity': eccentricity,
            'brightness': mean_brightness,
        })

    return temp_records, centroids


def compute_spatial_features(temp_records, centroids):
    """
    计算空间分布特征

    Args:
        temp_records: 形态学特征列表
        centroids: 质心坐标列表

    Returns:
        records: 完整特征列表（形态学+空间）
    """
    if len(temp_records) == 0:
        return []

    K = FEATURE_PARAMS['K']
    thresholds = FEATURE_PARAMS['thresholds']

    # 计算距离矩阵
    centroids_array = np.array(centroids)
    dist_matrix = cdist(centroids_array, centroids_array, metric='euclidean')

    records = []
    M = len(temp_records)

    for i in range(M):
        dists_all = dist_matrix[i, :]
        dists_others = np.delete(dists_all, i)

        if dists_others.size == 0:
            dists_sorted = np.array([0.0])
        else:
            dists_sorted = np.sort(dists_others)

        # 最近K个邻居特征
        n_total = dists_sorted.size
        topK = dists_sorted[:K] if n_total >= K else dists_sorted

        min_dist = float(dists_sorted[0]) if n_total >= 1 else 0.0
        kth_dist = float(dists_sorted[K-1]) if n_total >= K else float(dists_sorted[-1]) if n_total >= 1 else 0.0
        mean_topK = float(np.mean(topK)) if topK.size > 0 else 0.0
        std_topK = float(np.std(topK, ddof=1)) if topK.size > 1 else 0.0
        max_topK = float(np.max(topK)) if topK.size > 0 else 0.0
        min_max_ratio = (min_dist / max_topK) if max_topK > 0 else 0.0

        # 阈值计数特征
        count_within = {}
        for T in thresholds:
            count_within[f"count_within_{T}"] = int(np.sum(dists_others < T))

        # 全局距离统计
        if n_total >= 1:
            mean_all = float(np.mean(dists_sorted))
            median_all = float(np.median(dists_sorted))
            std_all = float(np.std(dists_sorted, ddof=1)) if n_total > 1 else 0.0
            max_all = float(np.max(dists_sorted))
            q75, q25 = np.percentile(dists_sorted, [75, 25])
            iqr_all = float(q75 - q25)
        else:
            mean_all = median_all = std_all = max_all = iqr_all = 0.0

        # 衍生特征
        area_K = np.pi * (kth_dist ** 2) if kth_dist > 0 else 0.0
        density_K = (K / area_K) if area_K > 0 else 0.0
        cluster_idx = (mean_topK / mean_all) if mean_all > 0 else 0.0
        relative_diff = ((kth_dist - min_dist) / kth_dist) if kth_dist > 0 else 0.0

        if topK.size >= 2:
            x = np.arange(1, topK.size + 1)
            y = topK
            a, b = np.polyfit(x, y, 1)
            decay_slope = float(a)
        else:
            decay_slope = 0.0

        # 合并所有特征
        feat_dict = temp_records[i].copy()
        feat_dict.update({
            "min_dist": min_dist,
            f"{K}th_dist": kth_dist,
            f"mean_top{K}": mean_topK,
            f"std_top{K}": std_topK,
            f"max_top{K}": max_topK,
            f"min_max_ratio_top{K}": min_max_ratio,
        })
        feat_dict.update(count_within)
        feat_dict.update({
            "mean_all": mean_all,
            "median_all": median_all,
            "std_all": std_all,
            "max_all": max_all,
            "iqr_all": iqr_all,
            "area_K": area_K,
            "density_K": density_K,
            "cluster_idx": cluster_idx,
            "relative_diff": relative_diff,
            "decay_slope_topK": decay_slope,
        })

        records.append(feat_dict)

    return records
