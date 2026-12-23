"""Part D: FastAPI backend. face.py loads the model once, at import."""
import tempfile, os
from typing import List
import cv2, numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import face

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

def read(upload):
    img = cv2.imdecode(np.frombuffer(upload.file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "That file is not an image.")
    return img

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/image")                     # used by image mode AND the live webcam
def image(file: UploadFile = File(...)):
    return {"faces": face.recognize(read(file))}

@app.post("/video")
def video(file: UploadFile = File(...), skip: int = Form(3)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(file.file.read())
    cap = cv2.VideoCapture(tmp.name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames, faces, i, spent = [], [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % max(skip, 1) == 0:       # model runs only on every Nth frame
            start = cv2.getTickCount()
            faces = face.recognize(frame)
            spent += (cv2.getTickCount() - start) / cv2.getTickFrequency()
            frames.append({"time": i / fps, "faces": faces})
        i += 1                          # frames in between reuse the last result
    cap.release(); os.remove(tmp.name)
    if not frames:
        raise HTTPException(400, "Could not read that video.")
    return {"frames": frames, "speed": round(len(frames) / max(spent, 1e-6), 1)}

@app.post("/enrol")
def enrol(name: str = Form(...), files: List[UploadFile] = File(...)):
    used = face.save_person(name.strip(), [read(f) for f in files])
    if not used:
        raise HTTPException(400, "No face found in those photos.")
    return {"name": name, "used": used}

@app.get("/gallery")
def gallery():
    return {"people": list(face.load_gallery())}