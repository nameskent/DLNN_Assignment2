"""
Evaluation metrics for deepfake detection.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    classification_report
)
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray = None,
    class_names: List[str] = None
) -> Dict[str, float]:
    """
    Calculate comprehensive metrics for classification.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_probs: Predicted probabilities (optional, for AUC)
        class_names: List of class names

    Returns:
        Dictionary of metrics
    """
    metrics = {}

    # Accuracy
    metrics['accuracy'] = accuracy_score(y_true, y_pred)

    # Precision, Recall, F1
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    metrics['precision'] = precision
    metrics['recall'] = recall
    metrics['f1'] = f1

    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = \
        precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)

    if class_names is not None:
        for i, class_name in enumerate(class_names):
            metrics[f'{class_name}_precision'] = precision_per_class[i]
            metrics[f'{class_name}_recall'] = recall_per_class[i]
            metrics[f'{class_name}_f1'] = f1_per_class[i]
            metrics[f'{class_name}_support'] = support_per_class[i]

    # AUC (if probabilities provided and binary classification)
    if y_probs is not None and len(np.unique(y_true)) == 2:
        try:
            if y_probs.ndim == 2 and y_probs.shape[1] == 2:
                # Binary classification with 2 columns
                metrics['auc'] = roc_auc_score(y_true, y_probs[:, 1])
            else:
                # Binary classification with 1 column
                metrics['auc'] = roc_auc_score(y_true, y_probs)
        except:
            pass

    return metrics


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = None
):
    """
    Print detailed classification report.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
    """
    print("\n" + "=" * 70)
    print("CLASSIFICATION REPORT")
    print("=" * 70)
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
    print(report)
    print("=" * 70 + "\n")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: str = None,
    normalize: bool = True
):
    """
    Plot confusion matrix.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save plot (optional)
        normalize: Whether to normalize the confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='.2f' if normalize else 'd',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Proportion' if normalize else 'Count'}
    )
    plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")

    plt.close()


def calculate_binary_metrics_from_multiclass(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray = None,
    real_class_idx: int = 0
) -> Dict[str, float]:
    """
    Convert multi-class predictions to binary (Real vs Fake) and calculate metrics.
    Assumes class 0 is "Real" and all others are "Fake".

    Args:
        y_true: Ground truth multi-class labels
        y_pred: Predicted multi-class labels
        y_probs: Predicted probabilities for each class (optional)
        real_class_idx: Index of the "Real" class (default: 0)

    Returns:
        Dictionary of binary metrics
    """
    # Convert to binary
    y_true_binary = (y_true != real_class_idx).astype(int)  # 0 = Real, 1 = Fake
    y_pred_binary = (y_pred != real_class_idx).astype(int)

    # Calculate binary probabilities if multi-class probs provided
    y_probs_binary = None
    if y_probs is not None:
        # Probability of "Fake" = sum of all non-real class probabilities
        y_probs_binary = 1 - y_probs[:, real_class_idx]

    return calculate_metrics(
        y_true_binary,
        y_pred_binary,
        y_probs_binary,
        class_names=['Real', 'Fake']
    )


if __name__ == "__main__":
    # Test metrics
    print("Testing metrics module...")

    # Dummy data
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 0, 1, 2, 0, 2, 2])
    class_names = ['Class0', 'Class1', 'Class2']

    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred, class_names=class_names)
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    # Classification report
    print_classification_report(y_true, y_pred, class_names)

    print("Metrics module loaded successfully!")
