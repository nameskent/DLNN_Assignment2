# Deepfake Detection: Demonstrating the Generalization Problem

A 1-day research sprint demonstrating that deepfake detectors trained on FaceForensics++ (FF++) overfit to dataset-specific artifacts and fail to generalize to unseen datasets like Celeb-DF.

## Overview

This repository implements a controlled experiment to prove a critical hypothesis:

**Hypothesis**: A multi-class deepfake detector trained on FF++ will achieve high accuracy (>90%) on its validation set but will catastrophically fail (<60% accuracy) when tested on an unseen dataset (Celeb-DF), demonstrating dataset-specific overfitting rather than learning general "fakeness" patterns.

## 🚀 Quick Start with Jupyter Notebooks (Recommended)

This project includes **interactive Jupyter notebooks** that guide you through the entire experiment step-by-step:

1. **01_data_exploration.ipynb** - Explore and visualize both datasets
2. **02_train_multiclass.ipynb** - Train the 6-class model (demonstrates the problem)
3. **03_evaluate_generalization.ipynb** - Evaluate and show the generalization failure
4. **04_train_binary_solution.ipynb** - Train the binary model with augmentation (the solution)
5. **05_final_comparison.ipynb** - Compare all results and draw conclusions

**To get started**:
```bash
cd notebooks
jupyter notebook
# Open 01_data_exploration.ipynb and follow along!
```

The notebooks include:
- ✓ Clear explanations and markdown documentation
- ✓ Step-by-step code execution
- ✓ Inline visualizations
- ✓ Interactive result analysis

**Alternatively**, you can use the command-line scripts (see [Manual Execution](#manual-execution) below).

## Project Structure

```
DLNN_Assignment2/
├── notebooks/                   # 📓 Jupyter notebooks (RECOMMENDED)
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_multiclass.ipynb
│   ├── 03_evaluate_generalization.ipynb
│   ├── 04_train_binary_solution.ipynb
│   └── 05_final_comparison.ipynb
├── configs/
│   └── config.yaml              # Experiment configuration
├── src/
│   ├── data/
│   │   ├── dataset.py          # Dataset classes (multi-class and binary)
│   │   ├── transforms.py       # Augmentation pipelines
│   │   └── __init__.py
│   ├── models/
│   │   ├── xception.py         # XceptionNet model definition
│   │   └── __init__.py
│   └── utils/
│       ├── metrics.py          # Evaluation metrics and visualization
│       ├── training.py         # Training utilities
│       └── __init__.py
├── results/
│   ├── checkpoints/            # Saved model weights
│   ├── plots/                  # Confusion matrices and visualizations
│   └── metrics/                # Evaluation results (JSON)
├── train_multiclass.py         # Train 6-class model (CLI version)
├── train_binary.py             # Train binary model (CLI version)
├── evaluate.py                 # Cross-dataset evaluation (CLI version)
├── compare_results.py          # Results comparison (CLI version)
├── quick_start.sh              # Automated experiment runner (CLI)
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Experimental Design

### Phase 1: Demonstrate the Problem (6-Class Model)

**Model**: XceptionNet with 6 output classes
- Class 0: Original (Real)
- Class 1: Fake_DeepFakes
- Class 2: Fake_Face2Face
- Class 3: Fake_FaceSwap
- Class 4: Fake_NeuralTextures
- Class 5: Fake_FaceShifter

**Training**:
- Dataset: FaceForensics++ (FF++)
- Augmentation: Minimal (HorizontalFlip only)
- Epochs: 10
- Expected Result: ~90-95% validation accuracy

**Evaluation**:
1. **Intra-dataset** (FF++ validation set): Should achieve >90% accuracy
2. **Cross-dataset** (Celeb-DF test set): Expected to fail with <60% accuracy

### Phase 2: The Solution (Binary Model with Augmentation)

**Model**: XceptionNet with 2 output classes (Real vs Fake)

**Key Changes**:
1. Binary classification (combines all fake types into one class)
2. Aggressive data augmentation:
   - JPEG compression (quality 30-100)
   - Gaussian blur and median blur
   - Gaussian noise
   - Downscaling/upscaling
   - Color jittering

**Expected Result**: Significantly improved generalization to Celeb-DF (>80% accuracy)

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd DLNN_Assignment2
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install timm (for XceptionNet)

```bash
pip install timm
```

## Dataset Setup

### FaceForensics++ (FF++)

Download from Kaggle: [fatimahirshad/faceforensics-c32-frames-cropped-aligned](https://www.kaggle.com/datasets/fatimahirshad/faceforensics-c32-frames-cropped-aligned)

Organize as:
```
data/faceforensics/
├── train/
│   ├── Original/
│   ├── Fake_DeepFakes/
│   ├── Fake_Face2Face/
│   ├── Fake_FaceSwap/
│   ├── Fake_NeuralTextures/
│   └── Fake_FaceShifter/
└── val/
    └── (same structure)
```

### Celeb-DF (v2)

Download from Kaggle: [nanduncs/1000-videos-split](https://www.kaggle.com/datasets/nanduncs/1000-videos-split)

Organize as:
```
data/celebdf/
└── test/
    ├── Real/
    └── Fake/
```

## Quick Start

Run the complete experiment automatically:

```bash
./quick_start.sh
```

This will:
1. Train the 6-class model on FF++
2. Evaluate on FF++ validation set (intra-dataset)
3. Evaluate on Celeb-DF test set (cross-dataset)
4. Generate comparison table showing the generalization failure

## Manual Execution

### Step 1: Train 6-Class Model

```bash
python train_multiclass.py \
    --train_dir data/faceforensics/train \
    --val_dir data/faceforensics/val \
    --batch_size 32 \
    --epochs 10 \
    --lr 0.0001 \
    --device cuda
```

### Step 2: Evaluate on FF++ (Intra-dataset)

```bash
python evaluate.py \
    --checkpoint results/checkpoints/multiclass_best.pth \
    --test_dir data/faceforensics/val \
    --dataset_type ff++ \
    --num_classes 6 \
    --binary_eval
```

### Step 3: Evaluate on Celeb-DF (Cross-dataset)

```bash
python evaluate.py \
    --checkpoint results/checkpoints/multiclass_best.pth \
    --test_dir data/celebdf/test \
    --dataset_type celebdf \
    --num_classes 6
```

### Step 4: Compare Results

```bash
python compare_results.py --results_dir results/metrics
```

### Step 5: Train Binary Model (Solution)

```bash
python train_binary.py \
    --train_dir data/faceforensics/train \
    --val_dir data/faceforensics/val \
    --batch_size 32 \
    --epochs 15 \
    --use_augmentation
```

### Step 6: Re-evaluate Binary Model on Celeb-DF

```bash
python evaluate.py \
    --checkpoint results/checkpoints/binary_best.pth \
    --test_dir data/celebdf/test \
    --dataset_type celebdf \
    --num_classes 2
```

## Expected Results

### Predicted Outcome Table

| Model    | Test Set          | Expected Accuracy | Conclusion                           |
|----------|-------------------|-------------------|--------------------------------------|
| 6-Class  | FF++ (Seen)       | ~90-95%          | ✓ Success: Model works on seen data |
| 6-Class  | Celeb-DF (Unseen) | ~50-60%          | ✗ Failure: Poor generalization      |
| Binary   | Celeb-DF (Unseen) | ~80-85%          | ✓ Improved: Better generalization   |

### Key Findings

1. **Overfitting to Source Artifacts**: The 6-class model learns FF++-specific compression artifacts, facial alignment patterns, and manipulation signatures rather than general deepfake characteristics.

2. **Binary + Augmentation = Better Generalization**: By combining all fake types into one class and applying aggressive augmentation, the model is forced to learn more robust, generalizable features.

3. **Performance Gap**: The ~30-40% accuracy drop from FF++ to Celeb-DF demonstrates the critical generalization problem in deepfake detection.

## Visualizations

The evaluation scripts automatically generate:

1. **Confusion Matrices** (`results/plots/`)
   - Multi-class confusion matrix
   - Binary (Real vs Fake) confusion matrix

2. **Classification Reports** (printed to console)
   - Per-class precision, recall, F1-score
   - Binary metrics

3. **Results JSON** (`results/metrics/`)
   - Detailed metrics for each evaluation
   - Used for comparison analysis

## Technical Details

### Model Architecture

- **Backbone**: XceptionNet (pretrained on ImageNet)
- **Input Size**: 299×299 pixels
- **Final Layer**: Modified fully connected layer (6 or 2 classes)

### Training Configuration

- **Optimizer**: Adam (lr=0.0001, weight_decay=0.00001)
- **Loss**: CrossEntropyLoss
- **Scheduler**: StepLR (step_size=5/7, gamma=0.1)
- **Batch Size**: 32
- **Device**: CUDA (if available)

### Augmentation Strategy (Binary Model)

- Random horizontal flip (p=0.5)
- JPEG compression (quality 30-100)
- Gaussian/Median blur
- Gaussian noise
- Downscaling
- Color jittering

## Key Scripts

### `train_multiclass.py`
Trains the 6-class model to demonstrate overfitting.

### `train_binary.py`
Trains the binary model with aggressive augmentation (solution approach).

### `evaluate.py`
Comprehensive evaluation script supporting:
- Multi-class evaluation
- Binary evaluation (Real vs Fake)
- Cross-dataset testing
- Confusion matrix generation

### `compare_results.py`
Analyzes and compares results from multiple evaluations to demonstrate the generalization gap.

## Citation

If you use this code for research, please consider citing the original datasets:

**FaceForensics++**:
```
@inproceedings{rossler2019faceforensicspp,
  title={FaceForensics++: Learning to Detect Manipulated Facial Images},
  author={Rössler, Andreas and Cozzolino, Davide and Verdoliva, Luisa and Riess, Christian and Thies, Justus and Nießner, Matthias},
  booktitle={ICCV},
  year={2019}
}
```

**Celeb-DF**:
```
@inproceedings{li2020celeb,
  title={Celeb-df: A large-scale challenging dataset for deepfake forensics},
  author={Li, Yuezun and Yang, Xin and Sun, Pu and Qi, Honggang and Lyu, Siwei},
  booktitle={CVPR},
  year={2020}
}
```

## Troubleshooting

### CUDA Out of Memory
Reduce batch size: `--batch_size 16` or `--batch_size 8`

### Slow Training
- Reduce `--num_workers` if CPU bottleneck
- Use smaller image size (not recommended for Xception)
- Use fewer epochs for initial testing

### Dataset Not Found
Ensure your data directories match the expected structure. Use symbolic links if needed:
```bash
ln -s /path/to/your/data data/faceforensics
```

## Future Work

1. Test on additional datasets (DFDC, DeeperForensics, etc.)
2. Experiment with other architectures (EfficientNet, Vision Transformers)
3. Implement domain adaptation techniques
4. Add ensemble methods
5. Explore self-supervised pretraining

## License

MIT License - See LICENSE file for details

## Acknowledgments

- XceptionNet architecture from timm library
- Dataset preprocessing inspired by various Kaggle kernels
- Augmentation strategy based on recent deepfake detection research

---

**Note**: This is a research demonstration project. For production deepfake detection, additional considerations (video analysis, temporal consistency, ensemble methods) are necessary.
