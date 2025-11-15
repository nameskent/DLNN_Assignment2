"""
Image transformation pipelines for training and evaluation.
"""
import torch
import torchvision.transforms as transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image


class AlbumentationsWrapper:
    """Wrapper to use Albumentations with PyTorch datasets."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img):
        if isinstance(img, Image.Image):
            img = np.array(img)
        augmented = self.transform(image=img)
        return augmented['image']


def get_train_transforms(img_size: int = 299, simple: bool = True):
    """
    Get training transforms.

    Args:
        img_size: Target image size (default 299 for Xception)
        simple: If True, use simple augmentation (HorizontalFlip only)

    Returns:
        Transform pipeline
    """
    if simple:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    else:
        # This won't be used for the initial 6-class model
        return get_augmented_transforms(img_size)


def get_val_transforms(img_size: int = 299):
    """
    Get validation/test transforms (no augmentation).

    Args:
        img_size: Target image size (default 299 for Xception)

    Returns:
        Transform pipeline
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])


def get_augmented_transforms(img_size: int = 299):
    """
    Get aggressive augmentation transforms for binary model training.
    This is the "solution" approach to force generalization.

    Args:
        img_size: Target image size

    Returns:
        Albumentations transform pipeline
    """
    transform = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),

        # Compression artifacts (helps generalize across different compression levels)
        A.ImageCompression(
            quality_lower=30,
            quality_upper=100,
            p=0.5
        ),

        # Blur (helps handle different image qualities)
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MedianBlur(blur_limit=7, p=1.0),
        ], p=0.3),

        # Noise (helps robustness)
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),

        # Scaling artifacts (helps handle different resolutions)
        A.OneOf([
            A.Downscale(scale_min=0.5, scale_max=0.75, p=1.0),
        ], p=0.3),

        # Color/brightness variations
        A.OneOf([
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=1.0),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0),
        ], p=0.3),

        # Normalize and convert to tensor
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])

    return AlbumentationsWrapper(transform)


if __name__ == "__main__":
    # Test transforms
    print("Simple training transforms:")
    simple_transform = get_train_transforms(simple=True)
    print(simple_transform)

    print("\nValidation transforms:")
    val_transform = get_val_transforms()
    print(val_transform)

    print("\nAugmented training transforms:")
    aug_transform = get_augmented_transforms()
    print("Augmented transforms loaded (using Albumentations)")
