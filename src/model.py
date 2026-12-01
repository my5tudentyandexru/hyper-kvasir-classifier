"""Архитектура модели."""

import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes, freeze_backbone=True):
    """ResNet-18 с ImageNet-весами и заменённой головой."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model