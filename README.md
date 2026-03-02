# HCA Cell Feature Extraction and Classification Tool

High-Content Analysis (HCA) Cell Image Feature Extraction and Machine Learning Classification Toolkit

## Paper Title

**Artificial Intelligence-Driven High-Content Imaging Decodes for NLRP7-Mutant Recurrent Hydatidiform Moles**

## Project Overview

This project uses Segment Anything Model (SAM) for cell segmentation, extracts morphological and spatial distribution features, and employs AutoGluon for machine learning classification. Suitable for automated analysis of high-content cell imaging experiments.

## Features

- **Automatic Cell Segmentation**: High-precision cell segmentation using SAM model
- **Multi-dimensional Feature Extraction**:
  - Morphological features: area, perimeter, circularity, eccentricity, etc.
  - Spatial distribution features: nearest neighbor distance, density, clustering index, etc.
- **Batch Processing**: Support for batch processing multiple directories and image pairs
- **Machine Learning Classification**: Automated feature classification based on AutoGluon

## Directory Structure

```
HCA_local/
├── scripts/              # Core code modules
│   ├── __init__.py
│   ├── config.py         # Configuration file
│   ├── image_processor.py        # Image preprocessing
│   ├── sam_segmentation.py       # SAM segmentation
│   ├── feature_extractor.py      # Feature extraction
│   ├── cell_feature_extraction.py # Main interface
│   └── batch_processor.py        # Batch processing
├── notebooks/            # Jupyter notebooks
│   └── autogluon_classifier.ipynb # ML classification interface
├── src/                  # Original source code
├── data/                 # Experimental data
├── models/               # SAM model weights
└── README.md
```

## Installation

```bash
# Create conda environment
conda create -n hca python=3.8
conda activate hca

# Install dependencies
pip install -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple \
    torch torchvision opencv-python numpy pandas \
    scikit-image scipy tqdm matplotlib \
    segment-anything autogluon
```

## Usage

### 1. Single Image Pair Feature Extraction

```python
from scripts import feature_extra

# Extract features from a single image pair
features = feature_extra(
    tif_path1="path/to/image_w1.tif",
    tif_path2="path/to/image_w2.tif"
)
```

### 2. Batch Processing

```python
from scripts import batch_process

# Batch process all subdirectories
batch_process(
    root_directory="/path/to/data",
    output_dir="/path/to/output"
)
```

### 3. Machine Learning Classification

Use `notebooks/autogluon_classifier.ipynb` for feature classification:

1. Load the extracted features CSV file
2. Define labels (according to experimental conditions)
3. Train AutoGluon model
4. Evaluate model performance and feature importance

## Configuration

Edit `scripts/config.py` to modify parameters:

```python
# SAM model path
SAM_CHECKPOINT_PATH = "models/sam_vit_h_4b8939.pth"

# Filter parameters
FILTER_PARAMS = {
    "min_area": 100,        # Minimum cell area
    "max_area": 1000,       # Maximum cell area
    "min_circularity": 0.8, # Minimum circularity
    "max_eccentricity": 0.8,# Maximum eccentricity
    "min_brightness": 95,   # Minimum brightness
}

# Feature extraction parameters
FEATURE_PARAMS = {
    "K": 10,                # Number of nearest neighbors
    "thresholds": [20, 50, 100],  # Distance thresholds
}
```

## Extracted Features

### Morphological Features (9)
- area: Cell area
- perimeter: Cell perimeter
- circularity: Circularity
- smoothness: Smoothness
- solidity: Solidity
- aspect_ratio: Aspect ratio
- eccentricity: Eccentricity
- brightness: Average brightness

### Spatial Distribution Features (20+)
- min_dist: Minimum neighbor distance
- Kth_dist: K-th nearest neighbor distance
- mean_topK: Mean distance of K nearest neighbors
- std_topK: Standard deviation of K nearest neighbor distances
- count_within_X: Number of neighbors within distance threshold
- density_K: K-neighborhood density
- cluster_idx: Clustering index
- etc.

## Data Format Requirements

- Input images: TIF format, supports uint8/uint16
- File naming: Paired images should end with `_w1.tif` and `_w2.tif`
- Directory structure: Subdirectories contain image pairs for the same experimental condition

## Model Download

SAM model weights should be placed in the `models/` directory:

```bash
# Download SAM ViT-H model
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth \
     -O models/sam_vit_h_4b8939.pth
```

## Notes

1. SAM model loads slowly on first use; subsequent calls will reuse the loaded model
2. GPU acceleration: Ensure CUDA is available to improve processing speed
3. Memory usage: Pay attention to memory usage when processing large images or batch processing
4. Model file is large (~3.3GB) and is excluded in .gitignore

## Citation

If using this tool, please cite:

- SAM: [Segment Anything](https://github.com/facebookresearch/segment-anything)
- AutoGluon: [AutoGluon-Tabular](https://auto.gluon.ai/)

## License

MIT License

## Contact

For questions or suggestions, please submit an Issue or contact the project maintainer at 12318580@zju.edu.cn.