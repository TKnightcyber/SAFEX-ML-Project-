import logging
import json
import time
from pathlib import Path
from datetime import datetime
import cv2
from collections import deque

class AlertManager:
    def __init__(self, log_dir="logs", screenshot_dir="static/alerts", max_alerts=50):
        self.log_dir = Path(log_dir)
        self.screenshot_dir = Path(screenshot_dir)
        self.max_alerts = max_alerts
        self.alerts = deque(maxlen=max_alerts)
        
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_file = self.log_dir / "alerts.jsonl"

    def trigger_alert(self, frame, detection_type, confidence, box):
        timestamp = datetime.now().isoformat()
        filename = f"{detection_type}_{int(time.time())}.jpg"
        filepath = self.screenshot_dir / filename
        
        # Save screenshot
        cv2.imwrite(str(filepath), frame)
        
        alert_data = {
            "timestamp": timestamp,
            "type": detection_type,
            "confidence": float(confidence),
            "image_url": f"/static/alerts/{filename}",
            "box": [float(x) for x in box]
        }
        
        self.alerts.appendleft(alert_data)
        self._log_to_file(alert_data)
        return alert_data

    def _log_to_file(self, data):
        with open(self.log_file, "a") as f:
            f.write(json.dumps(data) + "\n")

    def get_recent_alerts(self):
        return list(self.alerts)
