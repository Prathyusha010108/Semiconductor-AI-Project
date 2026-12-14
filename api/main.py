
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io
import numpy as np

app = FastAPI(
    title="Semiconductor AI Project API",
    description="AI-powered Wafer Defect and Process Intelligence System",
    version="1.0.0"
)

# Load the CNN model if TensorFlow is available
model = None

try:
    import tensorflow as tf
    model = tf.keras.models.load_model("models/wafer_defect_cnn.keras")
    print("CNN model loaded successfully!")
except Exception as e:
    print("CNN model not loaded:", e)

defect_labels = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Near-full", "Random", "Scratch"
]

@app.get("/")
def home():
    return {"message": "Semiconductor AI API is running!"}

@app.get("/health")
def health_check():
    return {"status": "healthy"}
@app.post("/upload-wafer")
async def upload_wafer(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        image.load()

        return {
            "message": "Image uploaded successfully",
            "filename": file.filename,
            "size": image.size,
            "format": image.format
        }

    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image")

@app.post("/predict")
async def predict_wafer(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="CNN model is unavailable. TensorFlow environment required."
        )

    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("L")
        image = image.resize((64, 64))

        image_array = np.array(image) / 255.0
        image_array = image_array.reshape(1, 64, 64, 1)

        predictions = model.predict(image_array)
        predicted_index = int(np.argmax(predictions[0]))

        return {
            "predicted_defect": defect_labels[predicted_index],
            "confidence": float(predictions[0][predicted_index])
        }

    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image or prediction error")
