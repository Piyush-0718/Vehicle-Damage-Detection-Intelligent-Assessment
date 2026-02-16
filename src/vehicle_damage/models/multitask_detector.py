from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn


class MultiTaskDamageDetector(nn.Module):
    def __init__(
        self,
        num_damage_types: int,
        num_severity_levels: int,
        num_impact_types: int,
        pretrained: bool = True,
        nms_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        # For custom num_classes, detector weights must be None; only backbone can be pretrained.
        weights = None
        weights_backbone = ResNet50_Weights.DEFAULT if pretrained else None
        self.detector = fasterrcnn_resnet50_fpn(
            weights=weights,
            weights_backbone=weights_backbone,
            num_classes=num_damage_types + 1,
        )
        self.detector.roi_heads.nms_thresh = nms_threshold

        rep_size = self.detector.roi_heads.box_predictor.cls_score.in_features
        self.damage_head = nn.Linear(rep_size, num_damage_types)
        self.severity_head = nn.Linear(rep_size, num_severity_levels)
        self.impact_head = nn.Linear(rep_size, num_impact_types)

    def _roi_features(self, images: List[torch.Tensor], boxes: List[torch.Tensor]) -> torch.Tensor:
        if all(b.numel() == 0 for b in boxes):
            device = images[0].device
            rep_size = self.detector.roi_heads.box_predictor.cls_score.in_features
            return torch.zeros((0, rep_size), device=device)

        transform_targets = [{"boxes": b} for b in boxes]
        image_list, transformed_targets = self.detector.transform(images, transform_targets)
        features = self.detector.backbone(image_list.tensors)
        transformed_boxes = [t["boxes"] for t in transformed_targets]
        box_features = self.detector.roi_heads.box_roi_pool(features, transformed_boxes, image_list.image_sizes)
        box_features = self.detector.roi_heads.box_head(box_features)
        return box_features

    def _aux_losses(self, box_features: torch.Tensor, targets: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        if box_features.numel() == 0:
            zero = box_features.sum() * 0.0
            return {
                "loss_damage_cls": zero,
                "loss_severity_cls": zero,
                "loss_impact_cls": zero,
            }

        damage_targets = []
        severity_targets = []
        impact_targets = []
        for t in targets:
            if t["labels"].numel() == 0:
                continue
            damage_targets.append(t["labels"] - 1)
            severity_targets.append(t["severity_labels"])
            impact_targets.append(t["impact_labels"])

        if len(damage_targets) == 0:
            zero = box_features.sum() * 0.0
            return {
                "loss_damage_cls": zero,
                "loss_severity_cls": zero,
                "loss_impact_cls": zero,
            }

        damage_targets = torch.cat(damage_targets, dim=0)
        severity_targets = torch.cat(severity_targets, dim=0)
        impact_targets = torch.cat(impact_targets, dim=0)

        damage_logits = self.damage_head(box_features)
        severity_logits = self.severity_head(box_features)
        impact_logits = self.impact_head(box_features)

        return {
            "loss_damage_cls": F.cross_entropy(damage_logits, damage_targets),
            "loss_severity_cls": F.cross_entropy(severity_logits, severity_targets),
            "loss_impact_cls": F.cross_entropy(impact_logits, impact_targets),
        }

    def _aux_predictions(
        self, images: List[torch.Tensor], detections: List[Dict[str, torch.Tensor]]
    ) -> List[Dict[str, torch.Tensor]]:
        boxes = [d["boxes"] for d in detections]
        if all(b.numel() == 0 for b in boxes):
            for d in detections:
                d["severity_scores"] = torch.zeros((0, self.severity_head.out_features), device=d["scores"].device)
                d["impact_scores"] = torch.zeros((0, self.impact_head.out_features), device=d["scores"].device)
                d["damage_scores"] = torch.zeros((0, self.damage_head.out_features), device=d["scores"].device)
            return detections

        box_features = self._roi_features(images, boxes)
        damage_probs = F.softmax(self.damage_head(box_features), dim=-1)
        severity_probs = F.softmax(self.severity_head(box_features), dim=-1)
        impact_probs = F.softmax(self.impact_head(box_features), dim=-1)

        start = 0
        for det in detections:
            n = det["boxes"].shape[0]
            end = start + n
            det["damage_scores"] = damage_probs[start:end]
            det["severity_scores"] = severity_probs[start:end]
            det["impact_scores"] = impact_probs[start:end]
            start = end
        return detections

    def forward(
        self,
        images: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        if self.training:
            if targets is None:
                raise ValueError("Targets are required in training mode.")

            detector_losses = self.detector(images, targets)
            gt_boxes = [t["boxes"] for t in targets]
            box_features = self._roi_features(images, gt_boxes)
            aux_losses = self._aux_losses(box_features, targets)
            return {**detector_losses, **aux_losses}

        detections = self.detector(images)
        detections = self._aux_predictions(images, detections)
        return detections
