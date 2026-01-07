from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI()

# Load model ONCE at startup
model = YOLO("model/best.pt")

@app.get("/")
def home():
    return {"status": "CowTrack YOLO backend running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    results = model(image)

    probs = results[0].probs
    class_id = probs.top1
    confidence = float(probs.top1conf)
    label = model.names[class_id]

    return {
        "disease": label,
        "confidence": round(confidence, 3)
    }
