from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T


class VehicleDamageDataset(Dataset):
    def __init__(
        self,
        annotation_file: str | Path,
        root_dir: str | Path,
        damage_types: List[str],
        severity_levels: List[str],
        impact_types: List[str],
        image_size: int = 1024,
        train: bool = True,
    ) -> None:
        self.annotation_file = Path(annotation_file)
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.train = train

        with open(self.annotation_file, "r", encoding="utf-8") as f:
            self.samples = json.load(f)

        self.damage_to_idx = {k: i for i, k in enumerate(damage_types)}
        self.severity_to_idx = {k: i for i, k in enumerate(severity_levels)}
        self.impact_to_idx = {k: i for i, k in enumerate(impact_types)}

        color_ops = [
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            T.RandomPhotometricDistort(p=0.3),
            T.RandomAutocontrast(p=0.2),
        ]
        self.color_aug = T.Compose(color_ops) if train else T.Identity()

    def __len__(self) -> int:
        return len(self.samples)

    def _resize_boxes(
        self, boxes: torch.Tensor, original_size: Tuple[int, int], new_size: Tuple[int, int]
    ) -> torch.Tensor:
        ow, oh = original_size
        nw, nh = new_size
        scale_x = nw / max(ow, 1)
        scale_y = nh / max(oh, 1)

        resized = boxes.clone()
        resized[:, [0, 2]] *= scale_x
        resized[:, [1, 3]] *= scale_y
        return resized

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image_path = self.root_dir / sample["file_name"]
        image = Image.open(image_path).convert("RGB")
        ow, oh = image.size

        annotations = sample.get("annotations", [])
        if len(annotations) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            cls_labels = torch.zeros((0,), dtype=torch.int64)
            severity_labels = torch.zeros((0,), dtype=torch.int64)
            impact_labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor([a["bbox"] for a in annotations], dtype=torch.float32)
            cls_labels = torch.tensor(
                [self.damage_to_idx[a["damage_type"]] + 1 for a in annotations], dtype=torch.int64
            )
            severity_labels = torch.tensor(
                [self.severity_to_idx[a["severity"]] for a in annotations], dtype=torch.int64
            )
            impact_labels = torch.tensor(
                [self.impact_to_idx[a["impact"]] for a in annotations], dtype=torch.int64
            )

        image = image.resize((self.image_size, self.image_size))
        image = T.ToImage()(image)
        image = T.ToDtype(torch.float32, scale=True)(image)
        image = self.color_aug(image)

        if boxes.numel() > 0:
            boxes = self._resize_boxes(boxes, (ow, oh), (self.image_size, self.image_size))
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0, self.image_size - 1)
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0, self.image_size - 1)

        area = (
            (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
            if boxes.numel() > 0
            else torch.zeros((0,), dtype=torch.float32)
        )
        iscrowd = torch.zeros((boxes.shape[0],), dtype=torch.int64)

        target: Dict[str, torch.Tensor] = {
            "boxes": boxes,
            "labels": cls_labels,
            "severity_labels": severity_labels,
            "impact_labels": impact_labels,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area,
            "iscrowd": iscrowd,
        }

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))
