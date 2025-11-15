# Experiment Analysis Notebook

This directory can contain Jupyter notebooks for interactive experimentation and analysis.

## Suggested Notebooks

### 1. `data_exploration.ipynb`
- Visualize sample images from FF++ and Celeb-DF
- Analyze class distributions
- Compare image quality and compression levels
- Explore differences between datasets

### 2. `model_visualization.ipynb`
- Visualize model predictions
- Generate saliency maps/attention maps
- Analyze which features the model focuses on
- Compare predictions on FF++ vs Celeb-DF

### 3. `results_analysis.ipynb`
- Load and visualize evaluation results
- Generate comparison plots
- Statistical analysis of performance differences
- Error analysis (which images are misclassified?)

### 4. `augmentation_testing.ipynb`
- Visualize augmentation effects
- Test different augmentation strategies
- Analyze impact on model robustness

## Quick Start

To create a new notebook:

```bash
cd notebooks
jupyter notebook
```

Then create a new notebook and import the project modules:

```python
import sys
sys.path.append('..')

from src.models import create_model, load_checkpoint
from src.data import DeepfakeDataset, get_val_transforms
from src.utils import calculate_metrics, plot_confusion_matrix

import torch
import matplotlib.pyplot as plt
import numpy as np
```

## Example: Loading and Visualizing Data

```python
from PIL import Image
import torchvision.transforms as transforms

# Load dataset
from src.data import DeepfakeDataset, get_class_mapping

class_to_idx = get_class_mapping("ff++")
transform = get_val_transforms()

dataset = DeepfakeDataset(
    root='../data/faceforensics/val',
    transform=None,  # Don't transform for visualization
    class_to_idx=class_to_idx
)

# Visualize samples
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for i, ax in enumerate(axes.flat):
    img, label = dataset[i]
    ax.imshow(img)
    ax.set_title(f"Class: {dataset.idx_to_class[label]}")
    ax.axis('off')
plt.tight_layout()
plt.show()
```

## Example: Model Inference

```python
import torch
from src.models import load_checkpoint, create_model
from src.data import get_val_transforms

# Load model
model = create_model(num_classes=6, pretrained=False)
model = load_checkpoint(model, '../results/checkpoints/multiclass_best.pth')

# Prepare image
transform = get_val_transforms()
img = Image.open('path/to/image.jpg')
img_tensor = transform(img).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(img_tensor)
    probabilities = torch.softmax(output, dim=1)
    predicted_class = output.argmax(1).item()

print(f"Predicted class: {predicted_class}")
print(f"Probabilities: {probabilities}")
```
