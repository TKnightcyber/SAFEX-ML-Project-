# SafeX Security — Real‑Time YOLOv11 Detection + Alerts

SafeX is a practical, end‑to‑end security monitoring system built on Ultralytics YOLOv11. It fine‑tunes models on a crime‑focused dataset, runs real‑time detection from a webcam, and serves a modern web dashboard that streams the video and surfaces recent alerts with snapshots and metadata.

## Highlights

- **Real‑time dashboard**: FastAPI + Jinja UI streams live frames and shows alert cards with confidence and captured image.
- **On‑device inference**: Uses Ultralytics `YOLO` with configurable confidence, CPU by default (GPU opt‑in).
- **Alerting pipeline**: Cooldown protection, JSONL logging, and saved screenshots under `static/alerts/`.
- **Simple CLI workflows**: Train, predict, evaluate, and export from one script with sensible defaults.
- **Crime dataset ready**: Repository includes a Roboflow‑imported dataset layout and metadata for quick start.

## What Makes It Unique

- **Security‑first UX**: A clean, Tailwind‑styled dashboard focused on actionable detections (e.g., `masked_man`, `weapon`).
- **Built‑in evidence capture**: Every alert saves a timestamped image and log entry for later review or auditing.
- **Zero‑to‑dashboard flow**: Start the server and get live video streaming plus alerts without additional wiring.
- **Production‑friendly pieces**: API endpoints for `/video_feed` and `/api/alerts` enable integration with external systems.

## Architecture

- **Inference loop**: `predict.py` runs a webcam stream, applies YOLOv11, updates a shared `GlobalState` frame, and triggers alerts.
- **Web server**: `server.py` starts FastAPI, serves the dashboard (`templates/index.html`), streams MJPEG frames, and exposes the alerts API.
- **Alert manager**: `src/alerts.py` writes snapshots and appends JSONL logs, offering recent alerts via an in‑memory buffer.
- **CLI**: `main.py` provides `train`, `predict`, `val`, and `export` commands; `train.py` is a focused training entry point.

## Quick Start

1) Create/activate the virtual environment and install deps

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Train (optional — skip if you already have a checkpoint)

```powershell
python main.py train --model yolo11m.pt --data data\dataset.yaml --epochs 50 --imgsz 640 --batch 16
```

3) Start the dashboard server (spawns inference in a background thread)

```powershell
python server.py
```

Visit http://localhost:8001 to see the live feed and recent alerts.

## CLI Workflows

- **Train**: fine‑tune YOLOv11 on the provided dataset.

```powershell
python main.py train --model yolo11m.pt --data data\dataset.yaml --epochs 50 --imgsz 640 --batch 16
```

- **Predict**: run inference on files/folders/streams (non‑dashboard usage).

```powershell
python main.py predict --model runs\crime\exp12\weights\best.pt --source data\crime.v10i.yolov11\test\images
```

- **Evaluate**: measure metrics on a dataset split.

```powershell
python main.py val --model runs\crime\exp12\weights\best.pt --data data\dataset.yaml --split val
```

- **Export**: produce deployment artifacts (e.g., ONNX).

```powershell
python main.py export --model runs\crime\exp12\weights\best.pt --format onnx
```

## Web Dashboard

- **Live video**: MJPEG stream exposed at `/video_feed` and rendered in `templates/index.html`.
- **Alerts panel**: Polls `/api/alerts` every 2 seconds to list new detections with type, confidence, time, and snapshot.
- **Styling**: TailwindCSS + custom styles under `static/css/style.css`.

Start it with:

```powershell
python server.py
```

## Alerts & Logging

- **Trigger conditions**: Alerts fire for selected classes (e.g., `masked_man`, `weapon`, `criminal`).
- **Cooldown**: A short global cooldown prevents alert spamming for the same class.
- **Artifacts**:
  - Snapshots saved under `static/alerts/` as JPGs.
  - Structured logs appended to `logs/alerts.jsonl` (one JSON object per line).

## Dataset

- Located under `data/crime.v10i.yolov11` in standard YOLO layout (`train/`, `valid/`, `test/` with `images/` and `labels/`).
- `data/dataset.yaml` references the dataset and class names; `data/crime_dataset_meta.json` includes split and class metadata.
- Roboflow import (license: CC BY 4.0) — adjust paths in `data/dataset.yaml` if you relocate the dataset.

## Project Structure

```
├── configs/              # Training overrides and examples
│   ├── yolov11_crime_settings.yaml
│   └── yolov11_train_example.yaml
├── data/                 # Dataset + metadata
│   ├── dataset.yaml
│   ├── crime_dataset_meta.json
│   └── crime.v10i.yolov11/
├── logs/                 # JSONL alert logs
├── runs/                 # Ultralytics outputs (training/predict/eval)
├── src/                  # Internal helpers
│   ├── alerts.py
│   └── config.py
├── templates/            # Dashboard HTML (Jinja)
│   └── index.html
├── static/               # Dashboard assets + alert snapshots
│   ├── css/style.css
│   └── alerts/
├── main.py               # Train/Predict/Val/Export CLI
├── train.py              # Training entry point
├── predict.py            # Inference loop used by the server
└── server.py             # FastAPI app serving the dashboard
```

## Requirements

Installed via `requirements.txt`:

- fastapi
- uvicorn
- jinja2
- opencv‑python
- ultralytics

## Tips

- **CPU vs GPU**: All commands default to CPU; pass `--device 0` to use CUDA GPU 0 where available.
- **Model path**: The server tries `runs/crime/exp12/weights/best.pt` first, then falls back to `yolo11m.pt`.
- **Confidence**: Lowering `conf` (e.g., to `0.25`) increases sensitivity but may add false positives.

For advanced Ultralytics usage and configuration, see the official docs: https://docs.ultralytics.com
