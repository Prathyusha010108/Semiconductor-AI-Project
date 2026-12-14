# AI-Powered Wafer Defect and Process Intelligence System

## 1. Project Overview

The **AI-Powered Wafer Defect and Process Intelligence System** is an experimental AI-based project designed to explore semiconductor wafer defect classification and manufacturing process data analysis.

The system combines deep learning, machine learning, document retrieval, and API integration to support wafer defect analysis and semiconductor knowledge retrieval.

## 2. Project Objectives

- Classify semiconductor wafer defect patterns using a Convolutional Neural Network (CNN).
- Analyze semiconductor manufacturing process data using machine learning techniques.
- Develop a semiconductor knowledge retrieval system.
- Integrate the trained CNN model with a FastAPI backend for local predictions.

## 3. Technologies Used

- Python
- TensorFlow / Keras
- ONNX Runtime
- NumPy
- Pandas
- Scikit-learn
- FastAPI
- Uvicorn
- Pillow
- Google Colab
- Git and GitHub

## 4. Project Modules

### Module 1: Machine Learning – SECOM Analysis

- Used the SECOM semiconductor manufacturing dataset.
- Performed data preprocessing and missing-value analysis.
- Studied class imbalance between pass and fail records.
- Experimented with Random Forest and Logistic Regression.
- Evaluated model performance using classification metrics.

### Module 2: Deep Learning – Wafer Defect Classification

- Used the WM-811K wafer map dataset.
- Preprocessed wafer maps into 64 × 64 grayscale images.
- Developed a CNN model for wafer defect classification.
- Classified eight wafer defect categories.
- Evaluated the model using test data.

**Test accuracy: Approximately 88.3%.**

Defect categories:
1. Center
2. Donut
3. Edge-Loc
4. Edge-Ring
5. Loc
6. Near-full
7. Random
8. Scratch

### Module 3: Semiconductor Knowledge Retrieval

- Created semiconductor knowledge documents.
- Implemented keyword-based document retrieval.
- Retrieved relevant information based on user questions.
- Identified the source document containing relevant information.

**Note:** The current implementation is a basic keyword-based retrieval prototype, not a complete generative RAG system.

### Module 4: FastAPI Backend and Model Integration

- Developed a FastAPI backend.
- Implemented API endpoints for health checks and model status.
- Added wafer image upload and validation.
- Converted the trained Keras model into ONNX format.
- Integrated ONNX Runtime for local model inference.
- Implemented wafer defect prediction through the API.

## 5. System Architecture

The project follows this general workflow:

1. Wafer map dataset is used for CNN training.
2. The trained CNN model is converted into ONNX format.
3. FastAPI receives wafer images from users.
4. Uploaded images are preprocessed into 64 × 64 grayscale inputs.
5. ONNX Runtime performs model inference.
6. The API returns the predicted defect category and confidence score.

## 6. Model Performance

The CNN model achieved approximately **88.3% test accuracy** on the wafer defect classification task.

A local API prediction was successfully tested through Swagger:

- Predicted defect: Loc
- Confidence: 98.98%
- HTTP response: 200 OK

The confidence value represents the model output for that particular image and does not guarantee prediction correctness.

## 7. Project Structure

```text
Semiconductor_AI_Project/
│
├── api/
│   └── main.py
│
├── data/
│   └── sample_wafer.png
│
├── docs/
│
├── models/
│   ├── wafer_defect_cnn.keras
│   └── wafer_defect_cnn.onnx
│
├── notebooks/
│
├── rag/
│   ├── knowledge_docs/
│   └── rag_assistant.py
│
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## 8. Installation and Execution

### Prerequisites

- Python
- Visual Studio Code
- Required Python packages

### Step 1: Clone the repository

```bash
git clone https://github.com/Prathyusha010108/Semiconductor-AI