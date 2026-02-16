# AI-Driven Image-Based Vehicle Damage Detection & Intelligent Assessment

## Hackathon Context

- Hackathon: Hero VIDA Campus Challenge Season 10
- Case Study: Case Study #2: Vehicle Damage Detection & Intelligent Assessment
- Problem Statement: AI-Driven Image-Based Vehicle Damage Detection & Intelligent Assessment

AI system for fast, explainable, and business-ready vehicle damage assessment from real-world images.

## 30-Second Summary (For Judges)

### What we built
- A multi-task computer vision pipeline that detects vehicle damage and returns:
  - damage type (`scratch`, `dent`, `crack`, `broken_or_missing_part`, `paint_damage`)
  - location (bounding boxes)
  - severity (`low`, `medium`, `high`)
  - impact (`cosmetic`, `functional`)
  - confidence score + explainability overlays

### How we built it
- `Faster R-CNN (ResNet50-FPN)` for localization
- Additional multi-task heads for severity and impact classification
- Robust preprocessing + augmentation for lighting, angles, blur, and occlusions
- Structured JSON output for direct integration with business systems

### Why it matters
- Reduces manual inspection time and inconsistency
- Lowers claim disputes and missed-damage leakage
- Works across insurance, dealer intake, service check-in, resale, and logistics handover

## Problem Statement

Vehicle inspections are still manual, subjective, and slow. Minor damages are frequently missed or assessed inconsistently, causing:
- delayed claims and operations
- customer disputes
- revenue leakage
- poor scalability across locations

This project addresses this with explainable automated visual assessment.

## Core Capabilities

- Damage detection and localization from smartphone/fixed-camera images
- Damage classification:
  - `scratch`
  - `dent`
  - `crack`
  - `broken_or_missing_part`
  - `paint_damage`
- Severity estimation: `low` / `medium` / `high`
- Impact classification: `cosmetic` / `functional`
- Confidence scoring and manual-review routing support
- Explainability: overlay boxes + heatmaps
- API-ready structured outputs

## System Architecture

1. Capture Layer
- Inputs: multi-view vehicle photos (front/rear/side/angled/close-up)
- Environments: day/night, indoor/outdoor, varied vehicle colors and types

2. Vision Inference Layer
- Backbone: esNet50-FPN`
- Detector: `Faster R-CNN`
- Multi-task heads:
  - damage class head
  - severity head
  - impact head

3. Explainability + Decision Layer
- Detection overlays
- Grad-CAM style saliency map
- Confidence thresholding for human fallback on uncertain cases

4. Integration Layer
- Output in JSON for claim/dealer/service/ERP workflow consumption

## Repository Structure

```text
configs/
  default.yaml
data/
  sample_annotations.json
scripts/
  train.py
  infer.py
src/
  vehicle_damage/
    config.py
    data/
      dataset.py
      transforms.py
    models/
      multitask_detector.py
    explainability/
      grad_cam.py
    utils/
      io.py
      visualization.py
requirements.txt
```

## Data Format

`data/sample_annotations.json` expects:

```json
[
  {
    "image_id": "img_0001",
    "file_name": "data/images/img_0001.jpg",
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

Where `bbox = [x_min, y_min, x_max, y_max]`.

## Quick Start

### 1) Environment setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Train

```bash
python scripts/train.py --config configs/default.yaml
```

### 3) Inference

```bash
python scripts/infer.py ^
  --config configs/default.yaml ^
  --checkpoint outputs/best_model.pt ^
  --image data\images\sample_001.jpg ^
  --out-dir outputs\inference
```

### 4) Output artifacts
- `outputs/inference/prediction.json`
- `outputs/inference/overlay.jpg`
- `outputs/inference/gradcam.jpg`

## Example JSON Output

```json
{
  "image": "data/images/sample_001.jpg",
  "predictions": [
    {
      "bbox": [164.9, 263.5, 385.9, 403.9],
      "damage_type": "scratch",
      "severity": "low",
      "impact": "cosmetic",
      "confidence": 0.54
    }
  ]
}
```

## Novelty and Differentiation

Compared to basic damage detectors, this solution adds:
- Joint localization + severity + impact reasoning in one pipeline
- Explainability outputs for trust and auditability
- Confidence-aware operational policy (automate high-confidence, review low-confidence)
- Practical integration-first design with structured outputs

## Deployment Strategy

- Cloud API mode for centralized processing
- Edge mode for low-latency sites
- Re-train loop from disputed/low-confidence cases
- Threshold calibration by business risk profile

## Evaluation Focus

- Detection quality (mAP / IoU)
- Severity and impact classification accuracy
- Confidence calibration quality
- Latency per image set
- Business metrics: inspection turnaround time, manual review rate, dispute reduction

## Project Assets (Submission Links)

- GitHub repository: [Repository](https://github.com/Piyush-0718/Vehicle-Damage-Detection-Intelligent-Assessment)
- One-slide submission deck: [One-Slide Deck]()
- 60-90 sec pitch video: [Pitch Video](https://drive.google.com/file/d/1cC-g0M_x3g9IPPUJQVNGyZgHtpbM-bMS/view?usp=sharing)

## Team

- Team name: piyushwadadare89
- Members: 1.Piyush Rajendra Wadadare
           2.Iswar Chandra Mondal
- Contact: piyushwadadare89@gmail.com



