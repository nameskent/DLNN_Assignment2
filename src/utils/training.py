"""
Training utilities and helper functions.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from typing import Dict, Tuple, Optional
import time


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    print_freq: int = 100
) -> Dict[str, float]:
    """
    Train model for one epoch.

    Args:
        model: Model to train
        dataloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        print_freq: Print frequency

    Returns:
        Dictionary with training metrics
    """
    model.train()

    losses = AverageMeter()
    accuracies = AverageMeter()
    batch_time = AverageMeter()

    end = time.time()
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")

    for i, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Calculate accuracy
        _, predicted = outputs.max(1)
        accuracy = predicted.eq(labels).sum().item() / labels.size(0)

        # Update metrics
        losses.update(loss.item(), images.size(0))
        accuracies.update(accuracy, images.size(0))
        batch_time.update(time.time() - end)
        end = time.time()

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'acc': f'{accuracies.avg:.4f}',
            'time': f'{batch_time.avg:.2f}s'
        })

    return {
        'loss': losses.avg,
        'accuracy': accuracies.avg
    }


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    return_predictions: bool = False
) -> Tuple[Dict[str, float], Optional[Tuple]]:
    """
    Validate model.

    Args:
        model: Model to validate
        dataloader: Validation data loader
        criterion: Loss function
        device: Device to validate on
        return_predictions: Whether to return predictions and labels

    Returns:
        Tuple of (metrics_dict, (predictions, labels, probabilities)) if return_predictions=True
        Otherwise just metrics_dict
    """
    model.eval()

    losses = AverageMeter()
    accuracies = AverageMeter()

    all_predictions = []
    all_labels = []
    all_probabilities = []

    pbar = tqdm(dataloader, desc="Validating")

    with torch.no_grad():
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Calculate accuracy
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            accuracy = predicted.eq(labels).sum().item() / labels.size(0)

            # Update metrics
            losses.update(loss.item(), images.size(0))
            accuracies.update(accuracy, images.size(0))

            # Store predictions
            if return_predictions:
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'acc': f'{accuracies.avg:.4f}'
            })

    metrics = {
        'loss': losses.avg,
        'accuracy': accuracies.avg
    }

    if return_predictions:
        predictions = np.array(all_predictions)
        labels = np.array(all_labels)
        probabilities = np.array(all_probabilities)
        return metrics, (predictions, labels, probabilities)
    else:
        return metrics


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    save_path: str
):
    """
    Save model checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer state to save
        epoch: Current epoch
        metrics: Training metrics
        save_path: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved to {save_path}")


if __name__ == "__main__":
    print("Training utilities module loaded successfully!")
