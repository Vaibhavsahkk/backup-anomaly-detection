import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta

# --- Configuration ---
NUM_ROWS = 50000
# Proportional anomaly counts for 50k rows
ANOMALY_BURST_DELETE = 150      # Number of rapid deletion "attacks"
ANOMALY_BURST_ENCRYPT = 200     # Number of rapid modification "attacks"

# Initialize Faker for generating realistic fake data
fake = Faker()

# Define our "cast of characters"
HOSTS = [f'host_{i:03}' for i in range(10)]
USERS = [fake.user_name() for i in range(50)]
OP_TYPES_NORMAL = ['backup', 'modify', 'modify', 'modify', 'create', 'delete']
OP_WEIGHTS_NORMAL = [0.4, 0.4, 0.1, 0.05, 0.05, 0.0] # Making delete rare

# --- Main Functions ---

def generate_normal_data(num_rows):
    """Generates a DataFrame of normal backup log activity."""
    print(f"Generating {num_rows} rows of normal data...")
    data = []
    start_time = datetime(2025, 1, 1)
    for i in range(num_rows):
        timestamp = start_time + timedelta(minutes=i * 10 + random.uniform(-5, 5))
        record = {
            'timestamp': timestamp,
            'host_id': random.choice(HOSTS),
            'file_path': fake.file_path(depth=random.randint(3, 7)),
            'op_type': random.choices(OP_TYPES_NORMAL, weights=OP_WEIGHTS_NORMAL, k=1)[0],
            'file_size': random.randint(1024, 1024 * 1024 * 10),  # 1KB to 10MB
            'user_id': random.choice(USERS),
            'is_anomaly': 0  # 0 for normal
        }
        data.append(record)
    return pd.DataFrame(data)

def inject_mass_deletes(df, num_bursts):
    """Injects mass deletion anomalies into the DataFrame."""
    print(f"Injecting {num_bursts} mass delete bursts...")
    anomaly_records = []
    for _ in range(num_bursts):
        # Pick a random point in time and a victim user/host for the attack
        attack_time = df['timestamp'].sample(1).iloc[0]
        victim_user = random.choice(USERS)
        victim_host = random.choice(HOSTS)

        # Each "burst" will contain several delete operations in rapid succession
        for i in range(random.randint(20, 50)):
            record = {
                'timestamp': attack_time + timedelta(seconds=random.uniform(1, 60)),
                'host_id': victim_host,
                'file_path': fake.file_path(depth=random.randint(3, 7)),
                'op_type': 'delete',
                'file_size': random.randint(1024, 1024 * 1024),
                'user_id': victim_user,
                'is_anomaly': 1  # Mark as anomaly
            }
            anomaly_records.append(record)
            
    anomaly_df = pd.DataFrame(anomaly_records)
    return pd.concat([df, anomaly_df], ignore_index=True)

def inject_encryption_event(df, num_bursts):
    """Injects mass modification (ransomware-style) anomalies."""
    print(f"Injecting {num_bursts} encryption event bursts...")
    anomaly_records = []
    for _ in range(num_bursts):
        # Pick a random point in time and a victim host for the attack
        attack_time = df['timestamp'].sample(1).iloc[0]
        victim_host = random.choice(HOSTS)
        attacker_user = random.choice(USERS) # A single user performs the attack

        # Each burst simulates a ransomware script modifying many files quickly
        for i in range(random.randint(50, 150)):
            record = {
                'timestamp': attack_time + timedelta(seconds=random.uniform(1, 120)),
                'host_id': victim_host,
                'file_path': fake.file_path(depth=random.randint(3, 7)) + ".encrypted", # Simulate file extension change
                'op_type': 'modify',
                'file_size': random.randint(1024, 1024 * 1024 * 5),
                'user_id': attacker_user,
                'is_anomaly': 1  # Mark as anomaly
            }
            anomaly_records.append(record)

    anomaly_df = pd.DataFrame(anomaly_records)
    return pd.concat([df, anomaly_df], ignore_index=True)

# --- Execution ---
if __name__ == "__main__":
    df_normal = generate_normal_data(NUM_ROWS)

    # Inject anomalies
    df_with_anomalies = inject_mass_deletes(df_normal, ANOMALY_BURST_DELETE)
    df_with_anomalies = inject_encryption_event(df_with_anomalies, ANOMALY_BURST_ENCRYPT)

    # Sort by time to simulate a real log file sequence
    final_df = df_with_anomalies.sort_values(by='timestamp').reset_index(drop=True)

    # Save to CSV
    output_path = 'backup_logs.csv'
    final_df.to_csv(output_path, index=False)

    print(f"\nDataset created successfully with {len(final_df)} total rows!")
    print(f"Saved to '{output_path}'")
    print("\nAnomaly distribution:")
    print(final_df['is_anomaly'].value_counts())
