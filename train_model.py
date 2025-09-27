import pandas as pd
import numpy as np  # <-- THE FIX IS HERE
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

print("--- Phase C: Preprocessing & Feature Engineering ---")

# --- 1. Load the Data ---
try:
    df = pd.read_csv('backup_logs.csv')
    print("Dataset 'backup_logs.csv' loaded successfully.")
except FileNotFoundError:
    print("Error: 'backup_logs.csv' not found. Make sure it's in the same directory.")
    exit()

# Convert timestamp to a proper datetime object
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Sort by timestamp to ensure chronological order
df = df.sort_values(by='timestamp').reset_index(drop=True)

# Set timestamp as the index for time-series operations
df.set_index('timestamp', inplace=True)
print("Timestamp column set as DataFrame index.")


# --- 2. Feature Engineering ---
print("Creating time-based features...")

# Feature 1: How many total operations happened on this host in the last 10 minutes?
df['host_ops_10min'] = df.groupby('host_id')['host_id'].transform(
    lambda x: x.rolling('10min').count()
)

# Feature 2: How many files did a specific user modify on this host in the last 30 minutes?
df['user_host_ops_30min'] = df.groupby(['host_id', 'user_id'])['host_id'].transform(
    lambda x: x.rolling('30min').count()
)

# Feature 3: How many files were deleted on this host in the last 5 minutes?
delete_counts = df[df['op_type'] == 'delete'].groupby('host_id')['host_id'].transform(
    lambda x: x.rolling('5min').count()
)
df['host_deletes_5min'] = delete_counts.reindex(df.index, fill_value=0)

# The first few rows will have NaN values from the rolling window, so we drop them
df.dropna(inplace=True)

print("Features created successfully.")
print(df.tail())


print("\n--- Phase D: Modeling ---")
# --- 3. Select Features & Target ---
features = ['host_ops_10min', 'user_host_ops_30min', 'host_deletes_5min']
X = df[features]
y_true = df['is_anomaly']

# Convert our 0s and 1s in y_true to the format IsolationForest expects (-1 for anomaly, 1 for normal)
y_true = y_true.apply(lambda x: -1 if x == 1 else 1)


# --- 4. Preprocess (Scaling) ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# --- 5. Train Model ---
print("Training Isolation Forest model...")
anomaly_proportion = df['is_anomaly'].sum() / len(df)
model = IsolationForest(contamination=anomaly_proportion, random_state=42)
model.fit(X_scaled)
y_pred = model.predict(X_scaled)
print("Model training complete.")


# --- 6. Evaluate ---
print("\n--- Model Performance Report ---")
print(classification_report(y_true, y_pred, target_names=['Normal (1)', 'Anomaly (-1)']))


# --- Phase E: Explainability ---
print("\n--- Phase E: Explainability Example ---")

# Find the first 5 anomalies predicted by our model
anomaly_indices = np.where(y_pred == -1)[0][:5]
print(f"Found {len(anomaly_indices)} anomalies to explain.")

# Get the original data for these anomalies
explained_anomalies = df.iloc[anomaly_indices]

print("\n--- Explaining 5 Sample Anomalies ---")
for i, row in explained_anomalies.iterrows():
    # Simple rule-based explanation
    reason = "High rate of general activity detected."
    if row['host_deletes_5min'] > 10:
        reason = f"Mass Deletion suspected: {int(row['host_deletes_5min'])} files deleted on host {row['host_id']} in 5 mins."
    elif row['user_host_ops_30min'] > 20:
        reason = f"Rapid Modifications suspected: User {row['user_id']} performed {int(row['user_host_ops_30min'])} operations on host {row['host_id']} in 30 mins."
    
    print(f"Anomaly at timestamp {i}: {reason}")


# --- Phase F: Save the Model & Scaler ---
print("\n--- Phase F: Saving Model and Scaler ---")

# Save the trained model to a file
joblib.dump(model, 'isolation_forest_model.joblib')

# Save the scaler as well, we'll need it for new data
joblib.dump(scaler, 'scaler.joblib')

print("Model and scaler saved successfully.")