# Real-Time Backup Metadata Anomaly Detection

This project is an end-to-end machine learning pipeline that detects anomalous events (like mass deletions or ransomware-style modifications) from simulated backup metadata logs, similar to systems used by companies like Rubrik.

## Problem Statement
To detect anomalous backup events (mass deletions, modifications, encryptions) using backup metadata to enable fast, surgical recovery.

## Features
- **Synthetic Data Generation:** A script to create realistic backup log data with injected anomalies.
- **Time-Series Feature Engineering:** Creates rolling time-window features to capture suspicious patterns.
- **Unsupervised ML Model:** Uses `IsolationForest` to detect anomalies without prior labels.
- **Explainable Predictions:** The model provides a human-readable reason for why an event was flagged as an anomaly.
- **Live API:** A REST API built with FastAPI to serve the model and provide real-time predictions.

## Tech Stack
- **Languages & Frameworks:** Python, FastAPI
- **Libraries:** Pandas, Scikit-learn, NumPy, Joblib, Uvicorn
- **Tools:** Git, GitHub, VS Code

## Setup and Usage
1. **Clone the repository:**
   ```bash
   git clone https://github.com/Vaibhavsahkk/backup-anomaly-detection.git
