from __future__ import annotations

import numpy as np
import torch


class GradCAM:
    def __init__(self, model: torch.nn.Module):
        self.model = model

    @torch.enable_grad()
    def generate(self, image_tensor: torch.Tensor) -> np.ndarray:
        self.model.eval()
        device = next(self.model.parameters()).device
        x = image_tensor.clone().detach().unsqueeze(0).to(device)
        x.requires_grad_(True)

        detections = self.model([x[0]])
        if len(detections) == 0 or detections[0]["scores"].numel() == 0:
            return np.zeros((x.shape[2], x.shape[3]), dtype=np.float32)

        top_score = detections[0]["scores"][0]
        self.model.zero_grad(set_to_none=True)
        top_score.backward(retain_graph=False)

        grads = x.grad.detach()[0]
        saliency = grads.abs().max(dim=0).values
        saliency = saliency - saliency.min()
        saliency = saliency / (saliency.max() + 1e-8)
        return saliency.cpu().numpy().astype(np.float32)
