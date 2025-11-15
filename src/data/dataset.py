"""
Dataset classes for deepfake detection experiments.
"""
import os
from pathlib import Path
from typing import Optional, Callable, Tuple, List

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class DeepfakeDataset(Dataset):
    """
    Generic dataset for deepfake detection.
    Expects directory structure:
        root/
            Original/
                img1.jpg
                img2.jpg
            Fake_DeepFakes/
                img1.jpg
                img2.jpg
            ...
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        class_to_idx: Optional[dict] = None
    ):
        """
        Args:
            root: Root directory containing class folders
            transform: Optional transforms to apply to images
            class_to_idx: Optional mapping from class names to indices
        """
        self.root = Path(root)
        self.transform = transform

        # Auto-detect classes if not provided
        if class_to_idx is None:
            classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
            self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        else:
            self.class_to_idx = class_to_idx

        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.samples = self._make_dataset()

    def _make_dataset(self) -> List[Tuple[Path, int]]:
        """Scan directory and create list of (image_path, class_idx) tuples."""
        samples = []

        for class_name, class_idx in self.class_to_idx.items():
            class_dir = self.root / class_name
            if not class_dir.exists():
                print(f"Warning: Class directory {class_dir} does not exist")
                continue

            for img_path in class_dir.glob("*"):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    samples.append((img_path, class_idx))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        # Load image
        img = Image.open(img_path).convert('RGB')

        # Apply transforms
        if self.transform:
            img = self.transform(img)

        return img, label

    def get_class_counts(self) -> dict:
        """Return count of samples per class."""
        counts = {cls: 0 for cls in self.class_to_idx.keys()}
        for _, label in self.samples:
            class_name = self.idx_to_class[label]
            counts[class_name] += 1
        return counts


class BinaryDeepfakeDataset(DeepfakeDataset):
    """
    Dataset that converts multi-class labels to binary (Real vs Fake).
    Assumes class index 0 is "Real" or "Original", all others are "Fake".
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        class_to_idx: Optional[dict] = None,
        real_class_name: str = "Original"
    ):
        super().__init__(root, transform, class_to_idx)
        self.real_class_name = real_class_name
        self.real_class_idx = self.class_to_idx.get(real_class_name, 0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, original_label = super().__getitem__(idx)

        # Convert to binary: 0 = Real, 1 = Fake
        binary_label = 0 if original_label == self.real_class_idx else 1

        return img, binary_label


def get_class_mapping(dataset_type: str = "ff++") -> dict:
    """
    Get standard class name to index mapping for known datasets.

    Args:
        dataset_type: Type of dataset ("ff++" or "celebdf")

    Returns:
        Dictionary mapping class names to indices
    """
    if dataset_type == "ff++":
        return {
            "Original": 0,
            "Fake_DeepFakes": 1,
            "Fake_Face2Face": 2,
            "Fake_FaceSwap": 3,
            "Fake_NeuralTextures": 4,
            "Fake_FaceShifter": 5,
        }
    elif dataset_type == "celebdf":
        return {
            "Real": 0,
            "Fake": 1,
        }
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


if __name__ == "__main__":
    # Test dataset loading
    import torchvision.transforms as transforms

    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    # Example usage
    print("Dataset module loaded successfully!")
    print("Available class mappings:")
    print("FF++:", get_class_mapping("ff++"))
    print("Celeb-DF:", get_class_mapping("celebdf"))
