# 🛡️ AI-Powered Anomaly Detection System

A production-ready real-time transaction anomaly and fraud detection system. This repository implements an unsupervised machine learning pipeline to identify rare fraudulent transactions ($0.172\%$ occurrence) in highly imbalanced credit card datasets. 

It trains **primarily on Normal (Class 0) transaction patterns**, learning a clean standard boundary, and flags any deviation as an anomaly/outlier. 

## Features
- **Unsupervised Anomaly Models**:
  - **Isolation Forest** (Scikit-Learn CPU)
  - **Autoencoder** (PyTorch Neural Network with GPU/CUDA acceleration on RTX 3050)
- **Modular Pipeline**: Clean data loading, standardization preprocessing scaling (`scaler.pkl`), feature engineering (log-amount, time-hour extraction), model evaluation, and visualizations.
- **FastAPI Backend**: Low-latency endpoints for single and batch predictions, file uploads, health checks, and live metrics retrieval.
- **Streamlit Dashboard**: A premium dark-theme web app supporting batch file upload scanning, individual transaction inspection forms, live streaming simulation logs, and interactive Plotly analytics charts.
- **Microservice Orchestration**: Full Docker and Docker Compose configurations.

---

## Project Structure
```
AI_Anomaly_Detection_System/
├── config/
│   └── config.yaml               # Settings for models, ports, and folder paths
├── data/
│   ├── raw/
│   │   └── creditcard.csv        # Kaggle credit card raw dataset (150MB)
│   ├── processed/
│   │   └── cleaned_data.csv      # Cleaned (de-duplicated) dataset
│   └── sample/
│       └── sample_transactions.csv# Short transaction log for demo uploads
├── src/
│   ├── data_loader.py            # Loads, cleans, and splits partitions
│   ├── preprocessing.py          # Fits and applies StandardScaler (saves scaler.pkl)
│   ├── feature_engineering.py    # Log Amount and cyclical Hour calculations
│   ├── train_model.py            # Fits CPU Isolation Forest and GPU PyTorch Autoencoder
│   ├── predict.py                # Runs model forward pass and anomaly scoring
│   ├── evaluate.py               # Compiles imbalanced metrics (Precision, Recall, F1, PR-AUC)
│   ├── visualization.py          # Saves evaluation charts (Conf. Matrix, PCA, ROC/PR curves)
│   ├── anomaly_detector.py       # Orchestrates the high-level system interface
│   └── utils.py                  # YAML and Logger configs (logs to app/anomaly/api files)
├── api/
│   ├── main.py                   # FastAPI service entrypoint
│   ├── routes/                   # Router endpoints: predict, upload, health, metrics
│   ├── services/                 # Model managers and cache layer
│   └── schemas/                  # Pydantic schema request/response validators
├── app/
│   ├── streamlit_app.py          # Streamlit UI runner & page router
│   ├── dashboard.py              # Custom CSS variables and styling cards
│   └── pages/                    # Sub-pages: home, upload, inspector, analytics, monitor
├── visualizations/               # Saved statistical PNG plots
├── logs/                         # File logging directories
├── tests/                        # Pytest suite files (preproc, model, API tests)
├── deployment/
│   ├── Dockerfile                # Image instructions
│   └── docker-compose.yml        # Multi-container orchestrator
├── requirements.txt              # Project package list
├── .env                          # App environment flags
└── run.py                        # Unified command line controller
```

---

## Local Setup & Quickstart

### 1. Prerequisites
- Python 3.10+
- An NVIDIA Graphic card (e.g. RTX 3050) with CUDA drivers installed (if using the PyTorch GPU Autoencoder).

### 2. Environment Setup
Clone/navigate to your project folder:
```bash
cd AI_Anomaly_Detection_System
```

Create a virtual environment and activate it:
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

Install requirements:
```bash
pip install -r requirements.txt
```

### 3. Run Pipeline via CLI (`run.py`)
We provide a unified command line tool `run.py` to trigger operations easily.

#### A. Train the Models
Train both the Isolation Forest and PyTorch Autoencoder (on GPU/CUDA if available) using:
```bash
python run.py train
```
This cleans the dataset, saves the fitted scaler (`scaler.pkl`), fits models, and writes checkpoints under `models/`.

#### B. Generate Evaluation Visualizations
Run evaluation on the test set and export all 8 diagnostic charts to `visualizations/`:
```bash
python run.py evaluate --model isolation_forest
```

#### C. Run the Pytest Suite
Verify components are working correctly:
```bash
python run.py test
```

---

## Launching services

### 1. Backend FastAPI Service
Start the FastAPI server:
```bash
python run.py api
```
The service will start at [http://localhost:8000](http://localhost:8000). You can access the interactive Swagger documentation at [http://localhost:8000/docs](http://localhost:8000/docs).

### 2. Streamlit Dashboard
Launch the web-app interface:
```bash
python run.py ui
```
Your browser will open to the dashboard at [http://localhost:8501](http://localhost:8501).

---

## Docker Deployment

You can deploy the entire stack as containerized microservices in one command:
```bash
docker-compose -f deployment/docker-compose.yml up --build
```
This builds and launches:
- **FastAPI container** (`anomaly_api_backend`) on port `8000`
- **Streamlit container** (`anomaly_streamlit_frontend`) on port `8501`

They run inside a shared Docker network and synchronize using mounted volumes to persist logs and trained models.
