"""Вспомогательные функции: денормализация, настройка multiprocessing."""

import multiprocessing
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    """Обратная нормализация тензора [C, H, W] -> np.ndarray [H, W, C] в [0, 1]."""
    img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img_np = img_np * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(img_np, 0, 1)


def setup_multiprocessing() -> None:
    """Установить start method 'spawn' (нужно на Windows). Безопасно при повторе."""
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass