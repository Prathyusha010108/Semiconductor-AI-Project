
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io
import numpy as np
import onnxruntime as ort

app = FastAPI(
    title="Semiconductor AI Project API",
    description="AI-powered Wafer Defect and Process Intelligence System",
    version="1.0.0"
)

# Load the ONNX CNN model
session = None
input_name = None

try:
    session = ort.InferenceSession(
        "models/wafer_defect_cnn.onnx"
    )
    input_name = session.get_inputs()[0].name
    print("ONNX CNN model loaded successfully!")

except Exception as e:
    print("ONNX model not loaded:", e)


# Wafer defect categories
defect_labels = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch"
]


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Semiconductor AI API is running!"
    }


# Health check endpoint
@app.get(
    "/health",
    summary="API Health Check",
    description="Check whether the Semiconductor AI API is running."
)
def health_check():
    return {
        "status": "healthy"
    }


# CNN model status endpoint
@app.get(
    "/model-status",
    summary="Check CNN Model Status",
    description="Check whether the trained wafer defect ONNX model is loaded."
)
def model_status():
    return {
        "model_loaded": session is not None,
        "prediction_environment": "Local ONNX Runtime"
    }


# Upload wafer image endpoint
@app.post(
    "/upload-wafer",
    summary="Upload Wafer Image",
    description="Upload and validate a wafer map image before defect analysis."
)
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
        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )


# Predict wafer defect endpoint
@app.post(
    "/predict",
    summary="Predict Wafer Defect",
    description="Classify a wafer map image using the trained CNN ONNX model."
)
async def predict_wafer(file: UploadFile = File(...)):

    if session is None:
        raise HTTPException(
            status_code=503,
            detail="ONNX CNN model is unavailable."
        )

    try:
        image_data = await file.read()

        image = Image.open(
            io.BytesIO(image_data)
        ).convert("L")

        image = image.resize((64, 64))

        image_array = np.array(
            image,
            dtype=np.float32
        ) / 255.0

        image_array = image_array.reshape(
            1, 64, 64, 1
        )

        predictions = session.run(
            None,
            {input_name: image_array}
        )[0]

        predicted_index = int(
            np.argmax(predictions[0])
        )

        return {
            "predicted_defect": defect_labels[predicted_index],
            "confidence": float(
                predictions[0][predicted_index]
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction error: {str(e)}"
        )
