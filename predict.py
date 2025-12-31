from __future__ import annotations

import argparse
import logging
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import DefaultDict, Optional, Any

import cv2
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes

# Define Global State for sharing frames between threads
class GlobalState:
    def __init__(self):
        self.current_frame = None

# Updated Class Mapping based on data_set_custom.yml
# names: ['masked_man', 'weapon', 'people', 'tarun', 'vishwas', 'adtiya']
CLASS_NAME_TO_ID = {
    "masked_man": 0,
    "weapon": 1,
    "people": 2,
}

# Alert Cooldowns to prevent spamming
ALERT_COOLDOWN = 2.0 # seconds
last_alert_time = defaultdict(float)

def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )

def run_inference_loop(alert_manager: Any, global_state: GlobalState) -> None:
    """
    Main inference loop called by the server.
    """
    # Configuration
    # Updated path to the found best.pt
    model_path = "runs/crime/exp12/weights/best.pt" 
    if not Path(model_path).exists():
        # Fallback
        logging.warning(f"Trained model not found at {model_path}, checking other locations...")
        # Try another common location just in case
        model_path = "yolo11m.pt"
    
    source = 0 # Webcam
    conf_thresh = 0.25 # Lowered from 0.4 to catch more detections
    
    logging.info(f"Loading model: {model_path}")
    try:
        model = YOLO(model_path)
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        return

    logging.info(f"Model classes: {model.names}")
    
    logging.info(f"Starting inference on source: {source}")
    results_generator = model.predict(
        source=source,
        stream=True,
        conf=conf_thresh,
        verbose=False
    )

    for result in results_generator:
        frame = result.plot()
        
        # Update global state for video stream
        global_state.current_frame = frame.copy()
        
        # Check for detections to alert
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Map class ID to name
                detected_class = model.names[cls_id]
                
                # Debug log for every detection
                # logging.info(f"Detected: {detected_class} {conf:.2f}")

                # Check for specific threats
                # We alert on 'masked_man' (intruder) and 'weapon'
                # Also checking for 'criminal' just in case the model uses that name
                if detected_class in ["masked_man", "weapon", "criminal"]:
                    current_time = time.time()
                    if current_time - last_alert_time[detected_class] > ALERT_COOLDOWN:
                        logging.info(f"Threat detected: {detected_class} ({conf:.2f})")
                        alert_manager.trigger_alert(
                            frame, 
                            detected_class, 
                            conf, 
                            box.xyxy[0].tolist()
                        )
                        last_alert_time[detected_class] = current_time

if __name__ == "__main__":
    # Standalone run for testing (without server)
    class MockAlertManager:
        def trigger_alert(self, frame, type, conf, box):
            print(f"ALERT: {type} {conf}")

    state = GlobalState()
    run_inference_loop(MockAlertManager(), state)
