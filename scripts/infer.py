from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.transforms import v2 as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from vehicle_damage.config import load_config
from vehicle_damage.explainability import GradCAM
from vehicle_damage.models import MultiTaskDamageDetector
from vehicle_damage.utils.io import ensure_dir, write_json
from vehicle_damage.utils.visualization import blend_heatmap, draw_detections, tensor_to_bgr


def preprocess(path: str | Path, image_size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    image = image.resize((image_size, image_size))
    x = T.ToImage()(image)
    x = T.ToDtype(torch.float32, scale=True)(x)
    return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="outputs/inference")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_dir(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    damage_labels = ckpt["damage_labels"]
    severity_labels = ckpt["severity_labels"]
    impact_labels = ckpt["impact_labels"]

    model = MultiTaskDamageDetector(
        num_damage_types=len(damage_labels),
        num_severity_levels=len(severity_labels),
        num_impact_types=len(impact_labels),
        pretrained=False,
        nms_threshold=float(cfg.inference["nms_threshold"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    image_size = int(cfg.train["image_size"])
    image_tensor = preprocess(args.image, image_size).to(device)

    with torch.no_grad():
        det = model([image_tensor])[0]

    score_threshold = float(cfg.inference["score_threshold"])
    keep = det["scores"] >= score_threshold
    boxes = det["boxes"][keep].detach().cpu()
    scores = det["scores"][keep].detach().cpu()
    det_labels = det["labels"][keep].detach().cpu() - 1
    severity_scores = det["severity_scores"][keep].detach().cpu()
    impact_scores = det["impact_scores"][keep].detach().cpu()
    damage_scores = det["damage_scores"][keep].detach().cpu()

    severity_ids = severity_scores.argmax(dim=1) if severity_scores.numel() else torch.zeros((0,), dtype=torch.long)
    impact_ids = impact_scores.argmax(dim=1) if impact_scores.numel() else torch.zeros((0,), dtype=torch.long)

    predictions = []
    for i in range(boxes.shape[0]):
        predictions.append(
            {
                "bbox": [float(x) for x in boxes[i].tolist()],
                "damage_type": damage_labels[int(det_labels[i])],
                "severity": severity_labels[int(severity_ids[i])],
                "impact": impact_labels[int(impact_ids[i])],
                "confidence": float(scores[i].item()),
                "damage_confidence": float(damage_scores[i].max().item()),
                "severity_confidence": float(severity_scores[i].max().item()),
                "impact_confidence": float(impact_scores[i].max().item()),
            }
        )

    write_json({"image": args.image, "predictions": predictions}, out_dir / "prediction.json")

    image_bgr = tensor_to_bgr(image_tensor.cpu())
    overlay = draw_detections(
        image_bgr=image_bgr,
        boxes=boxes.numpy(),
        scores=scores.numpy(),
        damage_labels=damage_labels,
        severity_labels=severity_labels,
        impact_labels=impact_labels,
        damage_ids=det_labels.numpy(),
        severity_ids=severity_ids.numpy(),
        impact_ids=impact_ids.numpy(),
    )
    cv2.imwrite(str(out_dir / "overlay.jpg"), overlay)

    cam = GradCAM(model)
    heatmap = cam.generate(image_tensor.detach())
    heatmap_overlay = blend_heatmap(image_bgr, heatmap)
    cv2.imwrite(str(out_dir / "gradcam.jpg"), heatmap_overlay)

    print(f"saved: {out_dir / 'prediction.json'}")
    print(f"saved: {out_dir / 'overlay.jpg'}")
    print(f"saved: {out_dir / 'gradcam.jpg'}")


if __name__ == "__main__":
    main()
