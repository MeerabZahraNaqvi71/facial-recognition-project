"""Shared code: find faces, make embeddings, gallery. Used by test.py and app.py."""
import json, os
import cv2, numpy as np, torch
from PIL import Image
from src.model import EmbeddingNet
from src.dataset import transform   # same preprocessing as training

GALLERY = "saved_model/gallery.json"
model = EmbeddingNet(embedding_size=128)
model.load_state_dict(torch.load("saved_model/model.pth", map_location="cpu", weights_only=True))
model.eval()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def detect(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return [[int(v) for v in box] for box in detector.detectMultiScale(gray, 1.1, 5)]

def embed(crops):                      # list of BGR images -> (N, 128) array
    batch = torch.stack([transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops])
    with torch.no_grad():
        return model(batch).numpy()

def centroid(embeddings):              # average, then back to length 1
    c = np.mean(embeddings, axis=0)
    return c / np.linalg.norm(c)

def biggest_face(img):
    boxes = detect(img)
    if not boxes:
        return None
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    return img[y:y+h, x:x+w]

def load_gallery():
    if not os.path.exists(GALLERY):
        return {}
    with open(GALLERY) as f:
        return json.load(f)

def save_person(name, images):
    crops = [c for c in (biggest_face(i) for i in images if i is not None) if c is not None]
    if not crops:
        return 0
    gallery = load_gallery()
    gallery[name] = centroid(embed(crops)).tolist()
    with open(GALLERY, "w") as f:
        json.dump(gallery, f)
    return len(crops)

def threshold():
    with open("saved_model/threshold.json") as f:
        return json.load(f)["threshold"]

def recognize(img):
    boxes = detect(img)
    if not boxes:
        return []
    gallery, limit, results = load_gallery(), threshold(), []
    for box, e in zip(boxes, embed([img[y:y+h, x:x+w] for x, y, w, h in boxes])):
        name, dist = "Unknown", None
        if gallery:
            dists = {n: float(np.linalg.norm(e - np.array(c))) for n, c in gallery.items()}
            best = min(dists, key=dists.get)
            dist = round(dists[best], 3)
            if dist <= limit:
                name = best
        results.append({"box": box, "name": name, "distance": dist})
    return results
