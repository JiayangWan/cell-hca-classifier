"""
批量处理脚本：遍历目录处理所有图像对并保存特征CSV
"""
import os
import pandas as pd
from tqdm import tqdm
from .cell_feature_extraction import feature_extra


def process_subdirectory(subdir_path):
    """
    处理子目录下所有成对的TIF图像

    Args:
        subdir_path: 子目录路径

    Returns:
        all_features: 所有特征列表
    """
    files = [f for f in os.listdir(subdir_path) if f.lower().endswith('.tif')]

    # 收集成对文件
    pairs = {}
    for f in files:
        f_lower = f.lower()
        if f_lower.endswith('_w1.tif'):
            base = f[:-7]
            pairs.setdefault(base, {})['w1'] = f
        elif f_lower.endswith('_w2.tif'):
            base = f[:-7]
            pairs.setdefault(base, {})['w2'] = f

    # 处理每对图像
    all_features = []
    for base, file_dict in tqdm(pairs.items(), desc="处理图像对"):
        if 'w1' in file_dict and 'w2' in file_dict:
            tif1_path = os.path.join(subdir_path, file_dict['w1'])
            tif2_path = os.path.join(subdir_path, file_dict['w2'])
            try:
                features = feature_extra(tif1_path, tif2_path)
                all_features.extend(features)
            except Exception as e:
                print(f"处理失败 {base}: {e}")
                continue

    return all_features


def batch_process(root_directory, output_dir=None):
    """
    批量处理根目录下所有子目录

    Args:
        root_directory: 根目录路径
        output_dir: 输出目录（默认为根目录）
    """
    if output_dir is None:
        output_dir = root_directory

    for subdir in tqdm(os.listdir(root_directory), desc="处理子目录"):
        subdir_path = os.path.join(root_directory, subdir)
        if os.path.isdir(subdir_path):
            print(f"\n处理子目录: {subdir}")
            features_list = process_subdirectory(subdir_path)

            if features_list:
                df = pd.DataFrame(features_list)
                output_csv = os.path.join(output_dir, f"{subdir}.csv")
                df.to_csv(output_csv, index=False)
                print(f"已保存: {output_csv}")
            else:
                print(f"未找到有效图像对: {subdir_path}")


if __name__ == "__main__":
    # 使用示例
    root_dir = "/path/to/your/data"
    batch_process(root_dir)
