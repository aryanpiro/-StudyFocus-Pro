import base64
import json
import os
import time
import csv
from typing import Dict, Any

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Body, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from ultralytics import YOLO
import mediapipe as mp

app = FastAPI(title="StudyFocus Pro", version="1.3")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(__file__)
STATIC_DIR = os.path.join(BASE_DIR, "..", "static")
LOG_DIR = os.path.join(BASE_DIR, "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Interest classes
INTEREST_CLASSES = {"person", "cell phone", "book", "laptop"}

# Mediapipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh

# Eye aspect ratio calculation
def eye_aspect_ratio(landmarks, eye_indices):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_indices]
    dist_vert1 = np.linalg.norm(np.array([p2.x, p2.y]) - np.array([p6.x, p6.y]))
    dist_vert2 = np.linalg.norm(np.array([p3.x, p3.y]) - np.array([p5.x, p5.y]))
    dist_horiz = np.linalg.norm(np.array([p1.x, p1.y]) - np.array([p4.x, p4.y]))
    return (dist_vert1 + dist_vert2) / (2.0 * dist_horiz)

# Track eye closure time
EYE_CLOSED_START = None
EYE_CLOSED_THRESHOLD = 3.0  # seconds
EAR_THRESHOLD = 0.2  # below this = eyes closed


@app.get("/")
async def root():
    return {"ok": True, "message": "StudyFocus Pro server running."}


def decode_base64_image(data_url: str) -> np.ndarray:
    _, b64data = data_url.split(",", 1)
    img_bytes = base64.b64decode(b64data)
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img


def run_yolo(img_bgr: np.ndarray) -> Dict[str, Any]:
    global EYE_CLOSED_START
    h, w = img_bgr.shape[:2]
    t0 = time.time()
    res = model.predict(img_bgr, imgsz=640, conf=0.35, verbose=False)[0]
    t1 = time.time()

    detections = []
    persons = 0
    phones = 0
    for box in res.boxes:
        cls_id = int(box.cls.item())
        cls_name = res.names[cls_id]
        if cls_name not in INTEREST_CLASSES:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf.item())
        detections.append({
            "class": cls_name,
            "conf": round(conf, 3),
            "bbox": [x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h]
        })
        if cls_name == "person":
            persons += 1
        if cls_name == "cell phone":
            phones += 1

    alerts = []
    if persons > 1:
        alerts.append("Multiple persons detected")
    if persons == 0:
        alerts.append("No person detected")
    if phones > 0:
        alerts.append("Phone detected")

    # Eye closed detection with Mediapipe
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        results = face_mesh.process(img_rgb)
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                left_eye_idx = [33, 160, 158, 133, 153, 144]
                right_eye_idx = [362, 385, 387, 263, 373, 380]

                EAR_LEFT = eye_aspect_ratio(face_landmarks.landmark, left_eye_idx)
                EAR_RIGHT = eye_aspect_ratio(face_landmarks.landmark, right_eye_idx)
                EAR = (EAR_LEFT + EAR_RIGHT) / 2.0

                if EAR < EAR_THRESHOLD:
                    if EYE_CLOSED_START is None:
                        EYE_CLOSED_START = time.time()
                    elif time.time() - EYE_CLOSED_START >= EYE_CLOSED_THRESHOLD:
                        alerts.append("Eyes closed for more than 3 seconds")
                else:
                    EYE_CLOSED_START = None

    return {
        "detections": detections,
        "perf_ms": int((t1 - t0) * 1000),
        "alerts": alerts
    }


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_text()
            payload = json.loads(msg)
            frame_data_url = payload.get("frame")
            if not frame_data_url:
                await ws.send_json({"error": "no_frame"})
                continue
            img = decode_base64_image(frame_data_url)
            results = run_yolo(img)
            await ws.send_json(results)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        await ws.close(code=1011, reason=str(e))


# -----------------------------
# CSV LOGGING ENDPOINTS
# -----------------------------
def _log_path(session_id: str) -> str:
    safe = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
    return os.path.join(LOG_DIR, f"{safe}.csv")


@app.post("/log_event")
async def log_event(
    session_id: str = Query(..., description="Client-generated session id"),
    payload: Dict[str, Any] = Body(...)
):
    path = _log_path(session_id)
    file_exists = os.path.exists(path)
    try:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "status", "details"])
            writer.writerow([payload.get("timestamp"), payload.get("status"), payload.get("details")])
        return {"ok": True}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/download_logs")
async def download_logs(session_id: str = Query(...)):
    path = _log_path(session_id)
    if not os.path.exists(path):
        return JSONResponse({"ok": False, "error": "No log for this session"}, status_code=404)
    return FileResponse(path, media_type="text/csv", filename=f"{session_id}.csv")
