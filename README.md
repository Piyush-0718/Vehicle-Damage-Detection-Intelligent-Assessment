# AI-Driven Image-Based Vehicle Damage Detection & Intelligent Assessment

Production-oriented baseline for multi-view vehicle damage analysis using deep learning.

## What this project provides

- Image preprocessing for noisy, real-world captures (mobile + fixed camera)
- Damage localization (bounding boxes)
- Damage classification:
  - scratch
  - dent
  - crack
  - broken_or_missing_part
  - paint_damage
- Severity estimation:
  - low
  - medium
  - high
- Functional impact estimation:
  - cosmetic
  - functional
- Confidence scores
- Explainability outputs:
  - Detection overlays
  - Grad-CAM heatmaps
- Structured JSON output for business systems

## Architecture overview

- Backbone: `resnet50` (ImageNet pretrained optional)
- Detection head: Faster R-CNN
- Multi-task heads (per detected region):
  - Damage type classifier
  - Severity classifier
  - Cosmetic vs functional classifier

This design keeps localization strong while adding explainable business attributes.

## Repository layout

``
configs/
  default.yaml
data/
  sample_annotations.json
scripts/
  train.py
  infer.py
src/
  vehicle_damage/
    __init__.py
    config.py
    data/
      __init__.py
      dataset.py
      transforms.py
    models/
      __init__.py
      multitask_detector.py
    explainability/
      __init__.py
      grad_cam.py
    utils/
      __init__.py
      io.py
      visualization.py
requirements.txt
``

## Data format

Annotations are expected as a JSON list:

```json
[
  {
    "image_id": "img_0001",
    "file_name": "images/img_0001.jpg",
    "width": 1280,
    "height": 720,
    "annotations": [
      {
        "bbox": [120, 220, 260, 310],
        "damage_type": "scratch",
        "severity": "low",
        "impact": "cosmetic"
      }
    ]
  }
]
```

Where `bbox` is `[x_min, y_min, x_max, y_max]`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python scripts/train.py --config configs/default.yaml
```

## Inference

```bash
python scripts/infer.py ^
  --config configs/default.yaml ^
  --checkpoint outputs/best_model.pt ^
  --image path\to\vehicle.jpg ^
  --out-dir outputs\inference
```

Outputs:

- `prediction.json` (structured machine-readable output)
- `overlay.jpg` (boxes + labels + confidence)
- `gradcam.jpg` (explainability heatmap)

## Notes on robustness and scale

- Strong augmentation for lighting, blur, noise, color shifts, perspective
- Built to work with multi-view images (train with front/rear/side/angled)
- Edge-ready path via TorchScript/ONNX export (add in deployment pipeline)
- Cloud-ready via stateless inference service pattern

## Next recommended steps

1. Replace `data/sample_annotations.json` with your labeled dataset.
2. Increase dataset size and class balance for severity calibration.
3. Add camera metadata for better confidence calibration per capture condition.
4. Add active-learning loop for disputed/low-confidence claims.
