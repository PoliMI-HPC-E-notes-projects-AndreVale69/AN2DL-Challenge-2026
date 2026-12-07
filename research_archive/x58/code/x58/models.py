"""Baseline architecture from notebook 08; no pretrained weights."""
import torch
from torch import nn

class SmallCNN(nn.Module):
    """Same architecture as notebook 07: 4 × [conv-BN-ReLU ×2, max-pool], GAP, dropout, linear (≈0.58 M parameters)."""
    def __init__(self, n_classes=10, widths=(32, 64, 128, 128), dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for c in widths:
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_classes))

    def forward(self, x):  # (B, 3, 128, 128) -> logits (B, 10)
        return self.head(self.features(x))


def make_model(arch):
    if arch=='baseline': return SmallCNN()
    if arch=='wide': return SmallCNN(widths=(40,80,160,160))
    raise ValueError(f'Unimplemented architecture: {arch}')
