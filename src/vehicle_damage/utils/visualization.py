from __future__ import annotations

from typing import List

import cv2
import numpy as np
import torch


def tensor_to_bgr(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def draw_detections(
    image_bgr: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    damage_labels: List[str],
    severity_labels: List[str],
    impact_labels: List[str],
    damage_ids: np.ndarray,
    severity_ids: np.ndarray,
    impact_ids: np.ndarray,
) -> np.ndarray:
    out = image_bgr.copy()
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.astype(int).tolist()
        label = (
            f"{damage_labels[damage_ids[i]]} | "
            f"{severity_labels[severity_ids[i]]} | "
            f"{impact_labels[impact_ids[i]]} | "
            f"{scores[i]:.2f}"
        )
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.putText(out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2)
    return out


def blend_heatmap(image_bgr: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    hm = np.clip(heatmap, 0.0, 1.0)
    hm_u8 = (hm * 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    return cv2.addWeighted(image_bgr, 0.6, hm_color, 0.4, 0.0)
