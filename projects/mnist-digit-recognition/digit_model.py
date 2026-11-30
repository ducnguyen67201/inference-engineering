"""The LeNet-style model shared by the notebook and the drawing pad."""

import torch
from torch import nn
from torch.nn import functional as F


def normalize_pixels(pixels):
    """Standardize [0, 1] grayscale pixels with MNIST training statistics."""
    return (pixels - 0.1307) / 0.3081


class DigitCNN(nn.Module):
    """Accept (batch, 1, 28, 28) images and return 10 logits per image."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward_with_features(self, images):
        first = F.relu(self.conv1(images))       # (batch, 6, 28, 28)
        second = F.relu(self.conv2(self.pool(first)))  # (batch, 16, 10, 10)
        logits = self.head(self.pool(second))   # (batch, 10)
        return logits, (first, second)

    def forward(self, images):
        logits, _ = self.forward_with_features(images)
        return logits


def load_model(weights_path):
    """Restore the locally trained weights for CPU inference."""
    model = DigitCNN()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return model.eval()
