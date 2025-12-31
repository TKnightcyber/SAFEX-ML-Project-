import cv2
import threading
import time
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path
import uvicorn
import logging

from src.alerts import AlertManager
from predict import run_inference_loop, GlobalState

app = FastAPI()

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

alert_manager = AlertManager()
global_state = GlobalState()

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/alerts")
async def get_alerts():
    return JSONResponse(content=alert_manager.get_recent_alerts())

def generate_frames():
    while True:
        if global_state.current_frame is not None:
            ret, buffer = cv2.imencode('.jpg', global_state.current_frame)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03) # ~30 FPS

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

def start_inference():
    # Run the YOLO inference in a separate thread
    # We pass the alert_manager and global_state to it
    try:
        run_inference_loop(alert_manager, global_state)
    except Exception as e:
        logging.error(f"Inference loop failed: {e}")

if __name__ == "__main__":
    # Start inference thread
    t = threading.Thread(target=start_inference, daemon=True)
    t.start()
    
    uvicorn.run(app, host="0.0.0.0", port=8001)
