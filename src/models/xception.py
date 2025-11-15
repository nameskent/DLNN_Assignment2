"""
XceptionNet model for deepfake detection.
Modified from torchvision's implementation to support custom number of classes.
"""
import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class XceptionNet(nn.Module):
    """
    XceptionNet model for deepfake detection.
    Uses pretrained weights from ImageNet and replaces final FC layer.
    """

    def __init__(self, num_classes: int = 6, pretrained: bool = True):
        """
        Args:
            num_classes: Number of output classes
            pretrained: Whether to use ImageNet pretrained weights
        """
        super(XceptionNet, self).__init__()

        # Load pretrained Xception (using torchvision's implementation via timm if available,
        # otherwise we'll use a custom implementation)
        try:
            import timm
            self.model = timm.create_model('xception', pretrained=pretrained)
            in_features = self.model.fc.in_features
            # Replace the final fully connected layer
            self.model.fc = nn.Linear(in_features, num_classes)
        except ImportError:
            # Fallback: use a basic CNN architecture if timm is not available
            print("Warning: timm not available. Using ResNet50 as backbone instead.")
            self.model = models.resnet50(pretrained=pretrained)
            in_features = self.model.fc.in_features
            self.model.fc = nn.Linear(in_features, num_classes)

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 3, 299, 299)

        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        return self.model(x)

    def freeze_backbone(self):
        """Freeze all layers except the final FC layer."""
        for name, param in self.model.named_parameters():
            if 'fc' not in name:
                param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all layers."""
        for param in self.model.parameters():
            param.requires_grad = True


def create_model(num_classes: int = 6, pretrained: bool = True) -> XceptionNet:
    """
    Factory function to create XceptionNet model.

    Args:
        num_classes: Number of output classes
        pretrained: Whether to use ImageNet pretrained weights

    Returns:
        XceptionNet model
    """
    return XceptionNet(num_classes=num_classes, pretrained=pretrained)


def load_checkpoint(
    model: XceptionNet,
    checkpoint_path: str,
    device: Optional[torch.device] = None
) -> XceptionNet:
    """
    Load model weights from checkpoint.

    Args:
        model: Model instance
        checkpoint_path: Path to checkpoint file
        device: Device to load model to

    Returns:
        Model with loaded weights
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    return model


if __name__ == "__main__":
    # Test model creation
    print("Testing XceptionNet model creation...")

    # Test 6-class model
    model_6class = create_model(num_classes=6, pretrained=True)
    print(f"6-class model created: {type(model_6class)}")
    print(f"Number of parameters: {sum(p.numel() for p in model_6class.parameters()):,}")

    # Test forward pass
    dummy_input = torch.randn(2, 3, 299, 299)
    output = model_6class(dummy_input)
    print(f"Output shape: {output.shape}")

    # Test 2-class model
    model_2class = create_model(num_classes=2, pretrained=True)
    print(f"\n2-class model created: {type(model_2class)}")
    output = model_2class(dummy_input)
    print(f"Output shape: {output.shape}")

    print("\nModel module loaded successfully!")
