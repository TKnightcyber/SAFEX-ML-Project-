from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


ROOT_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT_DIR / "runs"
RUNS_DIR.mkdir(exist_ok=True)


@dataclass(slots=True)
class TrainingConfig:
    """Configuration bundle used when fine-tuning a YOLO model."""

    model: str = "yolo11m.pt"
    data_yaml: Path = ROOT_DIR / "data" / "dataset.yaml"
    epochs: int = 100
    imgsz: int = 640
    batch: int = 16
    device: Optional[str] = "cpu"
    project: Path = RUNS_DIR
    name: str = "train"
    pretrained: bool = True
    workers: int = 8
    patience: int = 50
    lr0: float = 0.01
    lrf: float = 0.01

    def to_ultralytics_kwargs(self) -> Dict[str, Any]:
        """Transform the dataclass into the kwargs expected by `YOLO.train`."""

        kwargs: Dict[str, Any] = asdict(self)
        kwargs["project"] = str(self.project)
        kwargs["data"] = str(self.data_yaml)
        kwargs.pop("data_yaml", None)
        return {k: v for k, v in kwargs.items() if v is not None}


@dataclass(slots=True)
class PredictConfig:
    """Options controlling a single prediction run."""

    model: str
    source: str
    save: bool = True
    project: Path = RUNS_DIR
    name: str = "predict"
    imgsz: Optional[int] = None
    conf: float = 0.25
    iou: float = 0.7
    device: Optional[str] = None

    def to_ultralytics_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = asdict(self)
        kwargs["project"] = str(self.project)
        return {k: v for k, v in kwargs.items() if v is not None}


@dataclass(slots=True)
class ValConfig:
    """Validation/evaluation options."""

    model: str
    data_yaml: Path
    split: str = "val"
    imgsz: int = 640
    batch: int = 16
    device: Optional[str] = None
    project: Path = RUNS_DIR
    name: str = "val"

    def to_ultralytics_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = asdict(self)
        kwargs["project"] = str(self.project)
        kwargs["data"] = str(self.data_yaml)
        kwargs.pop("data_yaml", None)
        return {k: v for k, v in kwargs.items() if v is not None}


def ensure_path(path: Path) -> Path:
    """Create parent directories for a path and return the original path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    return path


__all__ = [
    "ROOT_DIR",
    "RUNS_DIR",
    "TrainingConfig",
    "PredictConfig",
    "ValConfig",
    "ensure_path",
]
