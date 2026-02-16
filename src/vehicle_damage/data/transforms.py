from __future__ import annotations

from typing import Callable

import torch
from torchvision.transforms import v2 as T


def build_train_transforms(image_size: int) -> Callable:
    return T.Compose(
        [
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Resize((image_size, image_size)),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            T.RandomPhotometricDistort(p=0.3),
            T.RandomAutocontrast(p=0.2),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
            T.RandomHorizontalFlip(p=0.5),
            T.SanitizeBoundingBoxes(),
        ]
    )


def build_eval_transforms(image_size: int) -> Callable:
    return T.Compose(
        [
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Resize((image_size, image_size)),
            T.SanitizeBoundingBoxes(),
        ]
    )
