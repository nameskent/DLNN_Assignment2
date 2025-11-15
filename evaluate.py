"""
Evaluation script for cross-dataset testing.
Tests the trained 6-class model on both FF++ (intra-dataset) and Celeb-DF (cross-dataset).
This demonstrates the generalization failure.
"""
import os
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

from src.models import create_model, load_checkpoint
from src.data import DeepfakeDataset, BinaryDeepfakeDataset, get_class_mapping, get_val_transforms
from src.utils import (
    validate,
    calculate_metrics,
    calculate_binary_metrics_from_multiclass,
    print_classification_report,
    plot_confusion_matrix
)


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate deepfake detector')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--test_dir', type=str, required=True,
                        help='Path to test data directory')
    parser.add_argument('--dataset_type', type=str, choices=['ff++', 'celebdf'],
                        default='ff++', help='Type of dataset being evaluated')
    parser.add_argument('--num_classes', type=int, default=6,
                        help='Number of classes in the model')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--save_dir', type=str, default='results/metrics',
                        help='Directory to save results')
    parser.add_argument('--binary_eval', action='store_true',
                        help='Convert predictions to binary (Real vs Fake) for evaluation')
    return parser.parse_args()


def main():
    args = parse_args()

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs('results/plots', exist_ok=True)

    # Create model
    print(f"\nLoading model from: {args.checkpoint}")
    model = create_model(num_classes=args.num_classes, pretrained=False)
    model = load_checkpoint(model, args.checkpoint, device)
    print(f"Model loaded successfully!")

    # Get class mapping based on dataset type
    if args.dataset_type == 'ff++':
        class_to_idx = get_class_mapping("ff++")
    else:
        # For Celeb-DF, we only have Real/Fake, but we'll still use 6-class model
        # Map Celeb-DF's Real to class 0 (Original) and Fake to other classes
        class_to_idx = {"Real": 0, "Fake": 1}

    # Create transforms
    print("\nCreating data transforms...")
    val_transform = get_val_transforms(img_size=299)

    # Create dataset
    print(f"\nLoading test data from: {args.test_dir}")
    test_dataset = DeepfakeDataset(
        root=args.test_dir,
        transform=val_transform,
        class_to_idx=class_to_idx
    )
    print(f"Test samples: {len(test_dataset)}")
    print(f"Class distribution: {test_dataset.get_class_counts()}")

    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # Evaluate
    print(f"\n{'='*70}")
    print(f"Starting evaluation...")
    print(f"{'='*70}\n")

    criterion = nn.CrossEntropyLoss()
    metrics, (predictions, labels, probabilities) = validate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        return_predictions=True
    )

    # Multi-class evaluation
    print(f"\n{'='*70}")
    print(f"MULTI-CLASS EVALUATION RESULTS")
    print(f"{'='*70}")
    print(f"Test Loss: {metrics['loss']:.4f}")
    print(f"Test Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")

    # Detailed metrics
    class_names = list(class_to_idx.keys())
    detailed_metrics = calculate_metrics(
        labels,
        predictions,
        probabilities,
        class_names
    )

    print(f"\nDetailed Metrics:")
    print(f"  Precision: {detailed_metrics['precision']:.4f}")
    print(f"  Recall: {detailed_metrics['recall']:.4f}")
    print(f"  F1-Score: {detailed_metrics['f1']:.4f}")

    # Classification report
    print_classification_report(labels, predictions, class_names)

    # Save confusion matrix
    cm_path = os.path.join('results/plots',
                          f'confusion_matrix_{args.dataset_type}_multiclass.png')
    plot_confusion_matrix(labels, predictions, class_names, save_path=cm_path)

    # Binary evaluation (Real vs Fake)
    if args.binary_eval or args.dataset_type == 'celebdf':
        print(f"\n{'='*70}")
        print(f"BINARY EVALUATION (Real vs Fake)")
        print(f"{'='*70}")

        binary_metrics = calculate_binary_metrics_from_multiclass(
            labels,
            predictions,
            probabilities,
            real_class_idx=0
        )

        print(f"Binary Accuracy: {binary_metrics['accuracy']:.4f} "
              f"({binary_metrics['accuracy']*100:.2f}%)")
        print(f"Binary Precision: {binary_metrics['precision']:.4f}")
        print(f"Binary Recall: {binary_metrics['recall']:.4f}")
        print(f"Binary F1-Score: {binary_metrics['f1']:.4f}")

        if 'auc' in binary_metrics:
            print(f"Binary AUC: {binary_metrics['auc']:.4f}")

        # Binary confusion matrix
        y_true_binary = (labels != 0).astype(int)
        y_pred_binary = (predictions != 0).astype(int)

        cm_binary_path = os.path.join('results/plots',
                                     f'confusion_matrix_{args.dataset_type}_binary.png')
        plot_confusion_matrix(
            y_true_binary,
            y_pred_binary,
            ['Real', 'Fake'],
            save_path=cm_binary_path
        )

        # Print binary classification report
        print_classification_report(y_true_binary, y_pred_binary, ['Real', 'Fake'])

    # Save results to JSON
    results = {
        'dataset_type': args.dataset_type,
        'checkpoint': args.checkpoint,
        'num_samples': len(test_dataset),
        'multiclass_metrics': {
            'accuracy': float(metrics['accuracy']),
            'loss': float(metrics['loss']),
            'precision': float(detailed_metrics['precision']),
            'recall': float(detailed_metrics['recall']),
            'f1': float(detailed_metrics['f1'])
        }
    }

    if args.binary_eval or args.dataset_type == 'celebdf':
        results['binary_metrics'] = {
            'accuracy': float(binary_metrics['accuracy']),
            'precision': float(binary_metrics['precision']),
            'recall': float(binary_metrics['recall']),
            'f1': float(binary_metrics['f1'])
        }
        if 'auc' in binary_metrics:
            results['binary_metrics']['auc'] = float(binary_metrics['auc'])

    # Save results
    results_path = os.path.join(args.save_dir, f'results_{args.dataset_type}.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    print(f"\n{'='*70}")
    print(f"Evaluation completed!")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
