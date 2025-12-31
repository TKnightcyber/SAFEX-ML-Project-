from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

from ultralytics import YOLO

from src.config import PredictConfig, TrainingConfig, ValConfig, ensure_path


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )


def run_train(args: argparse.Namespace) -> None:
    data_yaml = Path(args.data).expanduser().resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset yaml not found at {data_yaml}")

    project_dir = Path(args.project).expanduser().resolve()
    ensure_path(project_dir / args.name)

    config = TrainingConfig(
        model=args.model,
        data_yaml=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=project_dir,
        name=args.name,
        pretrained=not args.no_pretrained,
        workers=args.workers,
        patience=args.patience,
        lr0=args.lr0,
        lrf=args.lrf,
    )

    logging.info("Training %s for %s epochs", config.model, config.epochs)
    model = YOLO(config.model)
    results = model.train(**config.to_ultralytics_kwargs())
    logging.info("Training complete. Runs stored under %s", results.save_dir)


def run_predict(args: argparse.Namespace) -> None:
    project_dir = Path(args.project).expanduser().resolve()
    ensure_path(project_dir / args.name)

    config = PredictConfig(
        model=args.model,
        source=args.source,
        save=not args.no_save,
        project=project_dir,
        name=args.name,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )

    logging.info("Running inference with %s on %s", config.model, config.source)
    model = YOLO(config.model)
    results = model.predict(**config.to_ultralytics_kwargs())
    logging.info("Predictions written to %s", results[0].save_dir if results else project_dir / args.name)


def run_val(args: argparse.Namespace) -> None:
    data_yaml = Path(args.data).expanduser().resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset yaml not found at {data_yaml}")

    project_dir = Path(args.project).expanduser().resolve()
    ensure_path(project_dir / args.name)

    config = ValConfig(
        model=args.model,
        data_yaml=data_yaml,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=project_dir,
        name=args.name,
    )

    logging.info("Evaluating %s on split '%s'", config.model, config.split)
    model = YOLO(config.model)
    results = model.val(**config.to_ultralytics_kwargs())
    logging.info("Evaluation metrics: %s", results.results_dict)


def run_export(args: argparse.Namespace) -> None:
    project_dir = Path(args.project).expanduser().resolve()
    ensure_path(project_dir)

    logging.info("Exporting %s to %s format", args.model, args.format)
    model = YOLO(args.model)
    export_path = model.export(
        format=args.format,
        dynamic=args.dynamic,
        optimize=args.optimize,
        int8=args.int8,
        half=args.half,
        opset=args.opset,
        simplify=args.simplify,
        project=str(project_dir),
        name=args.name,
    )
    logging.info("Model export ready at %s", export_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage YOLOv11 workflows")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Fine-tune a YOLO model")
    train_parser.set_defaults(func=run_train)
    train_parser.add_argument("--model", default="yolo11m.pt", help="Model checkpoint to start from")
    train_parser.add_argument("--data", default="data\\dataset.yaml", help="Path to ultralytics data yaml")
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--imgsz", type=int, default=640)
    train_parser.add_argument("--batch", type=int, default=16)
    train_parser.add_argument("--device", default="cpu", help="Device spec, e.g. '0' or 'cpu'")
    train_parser.add_argument("--project", default="runs", help="Folder to store Ultralytics runs")
    train_parser.add_argument("--name", default="train", help="Run name inside the project folder")
    train_parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained weights usage")
    train_parser.add_argument("--workers", type=int, default=8, help="Dataloader worker threads")
    train_parser.add_argument("--patience", type=int, default=50, help="Early stopping patience")
    train_parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    train_parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate fraction")

    predict_parser = subparsers.add_parser("predict", help="Run inference on images or video")
    predict_parser.set_defaults(func=run_predict)
    predict_parser.add_argument("--model", default="runs/train/weights/best.pt", help="Model checkpoint to use")
    predict_parser.add_argument("--source", default="assets", help="File, folder, or stream to process")
    predict_parser.add_argument("--imgsz", type=int, help="Override inference resolution")
    predict_parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    predict_parser.add_argument("--iou", type=float, default=0.7, help="IoU NMS threshold")
    predict_parser.add_argument("--device", default="cpu", help="Device spec, e.g. '0' or 'cpu'")
    predict_parser.add_argument("--project", default="runs", help="Folder to store prediction results")
    predict_parser.add_argument("--name", default="predict", help="Prediction run name")
    predict_parser.add_argument("--no-save", action="store_true", help="Do not write output images")

    val_parser = subparsers.add_parser("val", help="Evaluate a model against a dataset")
    val_parser.set_defaults(func=run_val)
    val_parser.add_argument("--model", default="runs/train/weights/best.pt")
    val_parser.add_argument("--data", default="data\\dataset.yaml")
    val_parser.add_argument("--split", default="val", help="Dataset split to evaluate")
    val_parser.add_argument("--imgsz", type=int, default=640)
    val_parser.add_argument("--batch", type=int, default=16)
    val_parser.add_argument("--device", default="cpu")
    val_parser.add_argument("--project", default="runs")
    val_parser.add_argument("--name", default="val")

    export_parser = subparsers.add_parser("export", help="Export a model to deployment formats")
    export_parser.set_defaults(func=run_export)
    export_parser.add_argument("--model", default="runs/train/weights/best.pt")
    export_parser.add_argument("--format", default="onnx", help="Export format, e.g. onnx, openvino, engine")
    export_parser.add_argument("--dynamic", action="store_true", help="Enable dynamic input shapes if supported")
    export_parser.add_argument("--optimize", action="store_true", help="Run graph optimizations where available")
    export_parser.add_argument("--int8", action="store_true", help="INT8 quantization where backend supports it")
    export_parser.add_argument("--half", action="store_true", help="FP16 precision where backend supports it")
    export_parser.add_argument("--opset", type=int, help="ONNX opset override")
    export_parser.add_argument("--simplify", action="store_true", help="Simplify ONNX graph after export")
    export_parser.add_argument("--project", default="exports", help="Export artifact directory")
    export_parser.add_argument("--name", default="yolo_export", help="Export run name")

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    try:
        args.func(args)
    except Exception as exc:  # pragma: no cover - CLI guard
        logging.exception("Command failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
