@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        results = model(image)
        result = results[0]

        # CASE 1: Classification model
        if result.probs is not None:
            class_id = int(result.probs.top1)
            confidence = float(result.probs.top1conf)
            label = model.names[class_id]

            return {
                "disease": label,
                "confidence": round(confidence, 3),
                "type": "classification"
            }

        # CASE 2: Unexpected output (safety fallback)
        return {
            "error": "Model did not return classification probabilities",
            "details": "Ensure YOLO is trained in classification mode"
        }

    except Exception as e:
        return {
            "error": "Prediction failed",
            "details": str(e)
        }
