# AI-Powered Wafer Defect and Process Intelligence System

## Project Overview
This project explores AI techniques for semiconductor wafer defect classification and process intelligence using historical wafer datasets.

## Technologies
- Python
- Scikit-learn
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- LangChain and FAISS
- FastAPI

## Project Modules

### 1. Machine Learning
- SECOM dataset analysis
- Data preprocessing and missing-value handling
- Process anomaly and defect prediction experiments

### 2. Deep Learning
- WM-811K wafer map dataset
- CNN-based wafer defect classification
- TensorFlow and PyTorch exploration

### 3. Generative AI and Document Retrieval
- Semiconductor knowledge documents
- Keyword-based document retrieval
- Question-based information retrieval
- Source document identification

### 4. Backend
- FastAPI application
- Wafer image upload and validation endpoints

## Current Status
- SECOM dataset preprocessing and process analysis completed.
- CNN model trained on the WM-811K wafer map dataset.
- CNN model saved in the models folder.
- Keyword-based semiconductor document retrieval implemented and tested.
- FastAPI backend created.
- Wafer image upload and validation tested successfully.
- Local CNN prediction integration pending due to a TensorFlow environment issue.
## Note
This is an experimental project using historical datasets. It is not a production semiconductor manufacturing system.
## How to Run the Backend

1. Open the project folder in VS Code.
2. Activate the Python virtual environment.
3. Install the required dependencies.
4. Run the FastAPI application:

   python -m uvicorn api.main:app --reload

5. Open the API documentation:

   http://127.0.0.1:8000/docs

The image upload endpoint can be tested through the API documentation.

Note: Local CNN inference is not yet available.
## Limitations
- The document retrieval module uses keyword matching, not a generative language model.
- CNN training was completed in Google Colab.
- Local CNN prediction through FastAPI is not yet working.
- Process analysis uses historical SECOM data and is experimental.
- This project is an academic prototype, not a production manufacturing system.
## Docker Configuration

The project includes Docker configuration files for containerization.

### Files
- `Dockerfile` – Defines the Python environment and starts the FastAPI server.
- `.dockerignore` – Excludes unnecessary files from the Docker build.
- `requirements.txt` – Lists the required Python packages.

### Build and Run

After installing Docker:

```bash
docker build -t semiconductor-ai .
docker run -p 8000:8000 semiconductor-ai
```

Access the API documentation at:

`http://localhost:8000/docs`

**Status:** Docker configuration created. Image building and container execution are pending.
