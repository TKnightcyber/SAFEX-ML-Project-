from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "dataset.yaml"
DEFAULT_MODEL = "yolo11m.pt"
DEFAULT_PROJECT = PROJECT_ROOT / "runs" / "crime"


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv11 on the crime dataset")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Base model checkpoint to fine-tune")
    parser.add_argument("--data", default=str(DEFAULT_DATASET), help="Path to Ultralytics data yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu", help="Device spec, e.g. '0' or 'cpu'")
    parser.add_argument("--project", default=str(DEFAULT_PROJECT), help="Root folder for training runs")
    parser.add_argument("--name", default="train", help="Run name inside the project folder")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate fraction")
    parser.add_argument("--resume", action="store_true", help="Resume the last training run")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    data_yaml = Path(args.data).expanduser().resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset yaml not found at {data_yaml}")

    project_dir = Path(args.project).expanduser().resolve()
    ensure_dir(project_dir / args.name)

    model = YOLO(args.model)
    logging.info("Starting training: model=%s data=%s", args.model, data_yaml)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(project_dir),
        name=args.name,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        lr0=args.lr0,
        lrf=args.lrf,
        resume=args.resume,
    )
    logging.info("Training complete. Artifacts stored in %s", results.save_dir)


if __name__ == "__main__":
    main()
