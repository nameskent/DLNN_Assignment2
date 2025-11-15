"""
Training script for binary deepfake detection model (SOLUTION APPROACH).
This trains a Real vs Fake classifier with aggressive data augmentation
to force better generalization to unseen datasets.
"""
import os
import argparse
import yaml
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models import create_model
from src.data import (
    BinaryDeepfakeDataset,
    get_class_mapping,
    get_train_transforms,
    get_val_transforms,
    get_augmented_transforms
)
from src.utils import train_one_epoch, validate, save_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description='Train binary deepfake detector (solution)')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--train_dir', type=str, required=True,
                        help='Path to training data directory')
    parser.add_argument('--val_dir', type=str, required=True,
                        help='Path to validation data directory')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=15,
                        help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=0.0001,
                        help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--save_dir', type=str, default='results/checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--use_augmentation', action='store_true', default=True,
                        help='Use aggressive augmentation (recommended)')
    return parser.parse_args()


def main():
    args = parse_args()

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)

    # Get class mapping for multi-class dataset (we'll convert to binary)
    class_to_idx = get_class_mapping("ff++")
    print(f"\nOriginal class mapping: {class_to_idx}")

    # Create transforms
    print(f"\nCreating data transforms...")
    if args.use_augmentation:
        print("  Using AGGRESSIVE augmentation (for better generalization)")
        train_transform = get_augmented_transforms(img_size=299)
    else:
        print("  Using simple augmentation")
        train_transform = get_train_transforms(img_size=299, simple=True)

    val_transform = get_val_transforms(img_size=299)

    # Create datasets (Binary)
    print(f"\nLoading training data from: {args.train_dir}")
    train_dataset = BinaryDeepfakeDataset(
        root=args.train_dir,
        transform=train_transform,
        class_to_idx=class_to_idx,
        real_class_name="Original"
    )
    print(f"Training samples: {len(train_dataset)}")
    print(f"Original class distribution: {train_dataset.get_class_counts()}")

    print(f"\nLoading validation data from: {args.val_dir}")
    val_dataset = BinaryDeepfakeDataset(
        root=args.val_dir,
        transform=val_transform,
        class_to_idx=class_to_idx,
        real_class_name="Original"
    )
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Original class distribution: {val_dataset.get_class_counts()}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # Create model (Binary: 2 classes)
    num_classes = 2
    print(f"\nCreating XceptionNet model with {num_classes} classes (Binary)...")
    model = create_model(num_classes=num_classes, pretrained=True)
    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.00001
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=7,
        gamma=0.1
    )

    # Training loop
    print(f"\n{'='*70}")
    print(f"Starting BINARY model training for {args.epochs} epochs...")
    print(f"This is the SOLUTION approach with aggressive augmentation!")
    print(f"{'='*70}\n")

    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")

        # Train
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch
        )

        print(f"Train Loss: {train_metrics['loss']:.4f}, "
              f"Train Acc: {train_metrics['accuracy']:.4f}")

        # Validate
        val_metrics = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device
        )

        print(f"Val Loss: {val_metrics['loss']:.4f}, "
              f"Val Acc: {val_metrics['accuracy']:.4f}")

        # Update scheduler
        scheduler.step()

        # Save checkpoint
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            save_path = os.path.join(args.save_dir, 'binary_best.pth')
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics={
                    'train_loss': train_metrics['loss'],
                    'train_acc': train_metrics['accuracy'],
                    'val_loss': val_metrics['loss'],
                    'val_acc': val_metrics['accuracy']
                },
                save_path=save_path
            )
            print(f"✓ New best model saved! Val Acc: {best_val_acc:.4f}")

        # Save last checkpoint
        last_save_path = os.path.join(args.save_dir, 'binary_last.pth')
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics={
                'train_loss': train_metrics['loss'],
                'train_acc': train_metrics['accuracy'],
                'val_loss': val_metrics['loss'],
                'val_acc': val_metrics['accuracy']
            },
            save_path=last_save_path
        )

    print(f"\n{'='*70}")
    print(f"Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {os.path.join(args.save_dir, 'binary_best.pth')}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
