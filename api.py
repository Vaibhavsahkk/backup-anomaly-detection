import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# Create the FastAPI app object
app = FastAPI()

# --- 1. Load the trained model and scaler ---
# These files were created by your train_model.py script
try:
    model = joblib.load('isolation_forest_model.joblib')
    scaler = joblib.load('scaler.joblib')
    print("Model and scaler loaded successfully.")
except FileNotFoundError:
    print("Error: Model or scaler files not found. Please run train_model.py first.")
    model = None
    scaler = None

# --- 2. Define the input data structure ---
# Pydantic will automatically validate the input data for us
class FeatureInput(BaseModel):
    host_ops_10min: float
    user_host_ops_30min: float
    host_deletes_5min: float

# --- 3. Create the prediction endpoint ---
@app.post("/predict")
def predict_anomaly(features: FeatureInput):
    if model is None or scaler is None:
        return {"error": "Model not loaded. Please check server logs."}

    # Convert the input data into a DataFrame
    input_df = pd.DataFrame([features.dict()])

    # Scale the features using the loaded scaler
    input_scaled = scaler.transform(input_df)

    # Make a prediction (-1 for anomaly, 1 for normal)
    prediction = model.predict(input_scaled)
    
    # Get the decision score (how anomalous it is)
    score = model.decision_function(input_scaled)

    # --- 4. Provide an explanation ---
    is_anomaly = (prediction[0] == -1)
    reason = "Normal activity detected."
    if is_anomaly:
        # This is the same logic from your training script
        if features.host_deletes_5min > 10:
            reason = f"Mass Deletion suspected: {int(features.host_deletes_5min)} deletes in 5 mins."
        elif features.user_host_ops_30min > 20:
            reason = f"Rapid Modifications suspected: {int(features.user_host_ops_30min)} operations in 30 mins."
        else:
            reason = "High rate of general activity detected."

    # --- 5. Return the result ---
    return {
        "is_anomaly": bool(is_anomaly),
        "anomaly_score": float(score[0]),
        "reason": reason
    }

# A simple root endpoint to confirm the API is running
@app.get("/")
def read_root():
    return {"message": "Anomaly Detection API is running!"}
