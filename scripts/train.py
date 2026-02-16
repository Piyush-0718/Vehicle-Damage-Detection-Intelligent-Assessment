from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from vehicle_damage.config import load_config
from vehicle_damage.data import VehicleDamageDataset, collate_fn
from vehicle_damage.models import MultiTaskDamageDetector
from vehicle_damage.utils.io import ensure_dir, write_json


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    running = 0.0
    for images, targets in tqdm(loader, desc="train", leave=False):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        losses = model(images, targets)
        loss = sum(losses.values())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running += loss.item()

    return running / max(len(loader), 1)


@torch.no_grad()
def validate(model, loader, device):
    model.train()
    running = 0.0
    for images, targets in tqdm(loader, desc="val", leave=False):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        losses = model(images, targets)
        loss = sum(losses.values())
        running += loss.item()
    return running / max(len(loader), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    out_dir = ensure_dir(cfg.output_dir)

    damage_labels = cfg.labels["damage_types"]
    severity_labels = cfg.labels["severity"]
    impact_labels = cfg.labels["impact"]

    ds = VehicleDamageDataset(
        annotation_file=cfg.data["annotations"],
        root_dir=cfg.data["root_dir"],
        damage_types=damage_labels,
        severity_levels=severity_labels,
        impact_types=impact_labels,
        image_size=int(cfg.train["image_size"]),
        train=True,
    )

    val_split = float(cfg.train["val_split"])
    if len(ds) < 2:
        train_ds = ds
        val_ds = ds
    else:
        n_val = max(1, int(len(ds) * val_split))
        n_val = min(n_val, len(ds) - 1)
        n_train = len(ds) - n_val
        train_ds, val_ds = random_split(ds, [n_train, n_val])

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.train["batch_size"]),
        shuffle=True,
        num_workers=int(cfg.train["num_workers"]),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.train["batch_size"]),
        shuffle=False,
        num_workers=int(cfg.train["num_workers"]),
        collate_fn=collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiTaskDamageDetector(
        num_damage_types=len(damage_labels),
        num_severity_levels=len(severity_labels),
        num_impact_types=len(impact_labels),
        pretrained=bool(cfg.train["pretrained"]),
        nms_threshold=float(cfg.inference["nms_threshold"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train["lr"]),
        weight_decay=float(cfg.train["weight_decay"]),
    )

    best_val = float("inf")
    history = []
    epochs = int(cfg.train["epochs"])
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            ckpt = {
                "model_state": model.state_dict(),
                "config": cfg.raw,
                "damage_labels": damage_labels,
                "severity_labels": severity_labels,
                "impact_labels": impact_labels,
            }
            torch.save(ckpt, out_dir / "best_model.pt")

    write_json(history, out_dir / "history.json")
    print(f"best_val={best_val:.4f}")


if __name__ == "__main__":
    main()
