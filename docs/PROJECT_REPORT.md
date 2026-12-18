# AI-Powered Wafer Defect and Process Intelligence System

## 1. Abstract

The AI-Powered Wafer Defect and Process Intelligence System is an experimental artificial intelligence project designed to explore wafer defect classification and semiconductor manufacturing process analysis.

The project combines machine learning, deep learning, document retrieval and backend development.

A Convolutional Neural Network (CNN) is trained using the WM-811K wafer map dataset to classify eight types of wafer defects. The trained model is converted into ONNX format and integrated with a FastAPI backend using ONNX Runtime.

The project also includes SECOM manufacturing data analysis and a keyword-based semiconductor knowledge retrieval prototype.

## 2. Introduction

Semiconductor manufacturing involves complex processes in which wafer quality plays an important role.

Identifying defect patterns and analysing manufacturing data can help understand potential quality issues.

Artificial intelligence techniques provide methods for analysing manufacturing datasets and classifying wafer defect patterns.

This project explores the application of machine learning and deep learning techniques in semiconductor manufacturing.

## 3. Problem Statement

Semiconductor manufacturing produces large amounts of process and wafer inspection data.

Analysing these datasets manually can be challenging.

The project aims to explore an AI-based approach for:
- Classifying wafer defect patterns.
- Analysing manufacturing sensor data.
- Retrieving semiconductor-related information.
- Providing wafer defect predictions through an API.

## 4. Project Objectives

1. Analyse semiconductor manufacturing data using machine learning.
2. Develop a CNN model for wafer defect classification.
3. Classify eight wafer defect categories.
4. Develop a semiconductor knowledge retrieval prototype.
5. Convert the trained model into ONNX format.
6. Integrate the model with FastAPI for local predictions.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | CNN model training |
| ONNX Runtime | Model inference |
| NumPy | Numerical operations |
| Pandas | Dataset processing |
| Scikit-learn | Machine learning |
| FastAPI | Backend development |
| Uvicorn | API server |
| Pillow | Image processing |
| Google Colab | Model training environment |
| VS Code | Development environment |
| Git and GitHub | Version control |

## 6. Datasets Used

### 6.1 WM-811K Dataset

The WM-811K wafer map dataset was used for wafer defect classification.

The dataset contains wafer map images representing different defect patterns.

For this project:
- Eight defect categories were selected.
- Images were resized to 64 × 64 pixels.
- Images were converted into grayscale.
- Pixel values were normalized.
- The dataset was divided into training and testing sets.

Dataset used: 25,519 selected wafer maps.

Training samples: 20,415.

Testing samples: 5,104.

### 6.2 SECOM Dataset

The SECOM dataset was used for semiconductor manufacturing process analysis.

Dataset details:
- 1,567 records.
- 590 manufacturing sensor features.
- Pass and Fail target labels.
- Missing-value analysis and preprocessing were performed.

The dataset showed class imbalance, with approximately 93.36% Pass records and 6.64% Fail records.

## 7. System Architecture

The project consists of four major modules.

### Module 1: Machine Learning – SECOM Analysis

The SECOM dataset was analysed using Python and machine learning libraries.

Activities performed:
- Dataset loading.
- Missing-value analysis.
- Data preprocessing.
- Class imbalance analysis.
- Random Forest experimentation.
- Logistic Regression experimentation.
- Model evaluation.

The experiments showed that identifying the minority Fail class was challenging.

### Module 2: Deep Learning – Wafer Defect Classification

A Convolutional Neural Network was developed using TensorFlow/Keras.

The CNN architecture includes:
- Input layer.
- Convolutional layer with 32 filters.
- Max pooling layer.
- Convolutional layer with 64 filters.
- Max pooling layer.
- Flatten layer.
- Dense layer with 128 neurons.
- Dropout layer.
- Output layer with eight classes.

The model was trained using the selected WM-811K wafer map images.

The eight defect categories are:

1. Center
2. Donut
3. Edge-Loc
4. Edge-Ring
5. Loc
6. Near-full
7. Random
8. Scratch

### Module 3: Semiconductor Knowledge Retrieval

A basic keyword-based document retrieval system was developed using Python.

Implementation:
- Semiconductor knowledge documents were created in text format.
- Documents were stored in the knowledge_docs folder.
- Python keyword matching was implemented.
- Relevant documents were selected based on user questions.
- The source document name was returned with the retrieved content.

**Note:** This is a keyword-based retrieval prototype, not a complete generative RAG system.

### Module 4: FastAPI and ONNX Model Integration

The trained CNN model was converted from Keras format into ONNX format.

ONNX Runtime was integrated into the FastAPI backend to perform local inference.

The API includes:

| Endpoint | Function |
|---|---|
| GET / | API home message |
| GET /health | Health check |
| GET /model-status | Model loading status |
| POST /upload-wafer | Upload and validate wafer image |
| POST /predict | Predict wafer defect |

The prediction workflow:

1. User uploads a wafer image.
2. FastAPI receives the image.
3. Pillow converts it into grayscale.
4. Image is resized to 64 × 64 pixels.
5. Pixel values are normalized.
6. ONNX Runtime performs model inference.
7. The API returns the predicted defect category and confidence score.

## 8. Model Performance and Results

### 8.1 CNN Model

The CNN model achieved approximately 88.3% test accuracy on the selected wafer map dataset.

### 8.2 API Testing

The local prediction endpoint was tested successfully through Swagger documentation.

Sample result:

- Predicted defect: Loc
- Confidence: 98.98%
- HTTP response: 200 OK

The confidence value represents the model output for that particular sample and does not guarantee prediction correctness.

### 8.3 SECOM Analysis

The SECOM experiments demonstrated the difficulty of identifying minority Fail records in an imbalanced dataset.

Different approaches, including Random Forest, Logistic Regression and SMOTE-based experimentation, were evaluated.

The results indicated that further improvements are needed for reliable failure detection.

## 9. Software and Hardware Environment

Software:
- Windows operating system.
- Visual Studio Code.
- Python.
- Google Colab.
- Git and GitHub.
- FastAPI and ONNX Runtime.

Hardware:
- Computer capable of running Python development tools.
- Google Colab environment used for CNN training.

## 10. Limitations

1. The project is an experimental academic prototype.
2. The knowledge retrieval system currently uses keyword matching.
3. SECOM analysis is affected by class imbalance.
4. CNN prediction has been tested using sample images; broader validation is needed.
5. Docker configuration is available, but container execution has not been tested.
6. The system is not intended for direct production semiconductor manufacturing use.

## 11. Future Enhancements

- Improve minority-class detection in manufacturing data.
- Evaluate the CNN model using additional wafer images.
- Develop a more advanced semantic or generative knowledge retrieval system.
- Build a frontend interface for image uploads and predictions.
- Improve model evaluation and reliability.
- Test and deploy the application using Docker.

## 12. Conclusion

The AI-Powered Wafer Defect and Process Intelligence System demonstrates the application of artificial intelligence techniques in semiconductor manufacturing.

The project combines SECOM manufacturing data analysis, CNN-based wafer defect classification, semiconductor knowledge retrieval and FastAPI-based model integration.

The CNN model achieved approximately 88.3% test accuracy, and its ONNX version was successfully integrated with the local FastAPI application.

This project provided practical experience in machine learning, deep learning, image preprocessing, model conversion, API development and version control.

## 13. References

1. WM-811K Wafer Map Dataset – Kaggle.
2. SECOM Manufacturing Dataset – UCI Machine Learning Repository.
3. TensorFlow and Keras Documentation.
4. ONNX Runtime Documentation.
5. FastAPI Documentation.
6. Scikit-learn Documentation.