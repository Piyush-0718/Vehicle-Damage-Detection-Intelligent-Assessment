from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class AppConfig:
    raw: Dict[str, Any]

    @property
    def seed(self) -> int:
        return int(self.raw.get("seed", 42))

    @property
    def output_dir(self) -> Path:
        return Path(self.raw.get("output_dir", "outputs"))

    @property
    def labels(self) -> Dict[str, Any]:
        return self.raw["labels"]

    @property
    def data(self) -> Dict[str, Any]:
        return self.raw["data"]

    @property
    def train(self) -> Dict[str, Any]:
        return self.raw["train"]

    @property
    def inference(self) -> Dict[str, Any]:
        return self.raw["inference"]


def load_config(path: str | Path) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AppConfig(raw=raw)
