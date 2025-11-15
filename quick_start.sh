#!/bin/bash
# Quick start script for the deepfake generalization experiment

echo "=================================="
echo "Deepfake Generalization Experiment"
echo "=================================="
echo ""

# Check if data directories exist
if [ ! -d "data/faceforensics/train" ]; then
    echo "ERROR: FaceForensics++ training data not found!"
    echo "Please download the dataset and organize it as:"
    echo "  data/faceforensics/train/"
    echo "  data/faceforensics/val/"
    echo ""
    echo "Recommended Kaggle dataset:"
    echo "  - fatimahirshad/faceforensics-c32-frames-cropped-aligned"
    exit 1
fi

if [ ! -d "data/celebdf/test" ]; then
    echo "ERROR: Celeb-DF test data not found!"
    echo "Please download the dataset and organize it as:"
    echo "  data/celebdf/test/"
    echo ""
    echo "Recommended Kaggle dataset:"
    echo "  - nanduncs/1000-videos-split"
    exit 1
fi

echo "Step 1: Training 6-Class Model (Demonstrates Overfitting)"
echo "=========================================================="
python train_multiclass.py \
    --train_dir data/faceforensics/train \
    --val_dir data/faceforensics/val \
    --batch_size 32 \
    --epochs 10 \
    --lr 0.0001 \
    --device cuda

echo ""
echo "Step 2: Evaluate on FF++ (Intra-dataset - Should be HIGH)"
echo "==========================================================="
python evaluate.py \
    --checkpoint results/checkpoints/multiclass_best.pth \
    --test_dir data/faceforensics/val \
    --dataset_type ff++ \
    --num_classes 6 \
    --binary_eval

echo ""
echo "Step 3: Evaluate on Celeb-DF (Cross-dataset - Should be LOW)"
echo "=============================================================="
python evaluate.py \
    --checkpoint results/checkpoints/multiclass_best.pth \
    --test_dir data/celebdf/test \
    --dataset_type celebdf \
    --num_classes 6

echo ""
echo "Step 4: Compare Results"
echo "========================"
python compare_results.py --results_dir results/metrics

echo ""
echo "=================================="
echo "Experiment Complete!"
echo "=================================="
echo ""
echo "Next steps (SOLUTION):"
echo "  1. Train binary model with augmentation:"
echo "     python train_binary.py --train_dir data/faceforensics/train \\"
echo "                            --val_dir data/faceforensics/val \\"
echo "                            --use_augmentation"
echo ""
echo "  2. Re-evaluate on Celeb-DF to see improvement"
