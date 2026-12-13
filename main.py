
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io

app = FastAPI(
    title="Semiconductor AI Project API",
    description="AI-powered Wafer Defect and Process Intelligence System",
    version="1.0.0"
)

@app.get("/")
def home():
    return {
        "message": "Semiconductor AI API is running!",
        "status": "success"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Wafer Defect Detection API"
    }

@app.post("/upload-wafer")
async def upload_wafer(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("L")

        return {
            "filename": file.filename,
            "image_size": image.size,
            "message": "Wafer image uploaded successfully"
        }

    except Exception:
        return {
            "error": "Invalid image file"
        }
