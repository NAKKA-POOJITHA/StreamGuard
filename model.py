import os
import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Import configurations
try:
    from utils.config import MODEL_PATH
except ImportError:
    # Fallback if config is not available or path is resolved differently
    MODEL_PATH = "models/model.pkl"

FEATURE_COLUMNS = [
    "amount",
    "transactions_per_ip_10s",
    "transactions_per_user_60s",
    "avg_amount_last_60s",
    "transaction_velocity"
]

def generate_synthetic_data(n_samples: int = 15000, anomaly_ratio: float = 0.03):
    """
    Generates a realistic transaction dataset containing normal spending profiles
    and several distinct injected fraud patterns.
    """
    logger.info(f"Generating {n_samples} synthetic transaction events with {anomaly_ratio*100:.1f}% fraud ratio...")
    np.random.seed(42)
    
    n_anomalies = int(n_samples * anomaly_ratio)
    n_normal = n_samples - n_anomalies
    
    # 1. Generate normal transactions
    normal_data = {
        # Normal transaction amounts centered around $45, standard deviation of $25 (min $1.0)
        "amount": np.maximum(1.0, np.random.normal(loc=45.0, scale=25.0, size=n_normal)),
        # Standard low-frequency transactions (usually 1 or 2 per IP in a short window)
        "transactions_per_ip_10s": np.random.poisson(lam=1.1, size=n_normal) + 1,
        # Standard low-frequency per user in 60s
        "transactions_per_user_60s": np.random.poisson(lam=1.3, size=n_normal) + 1,
        # Average spending over last 60s is closely aligned to current transaction amount
        "avg_amount_last_60s": np.maximum(1.0, np.random.normal(loc=43.0, scale=22.0, size=n_normal)),
        # Normal transaction velocity (low speed, time difference 10 to 300s, velocity = 1 / time_diff)
        "transaction_velocity": 1.0 / (np.random.uniform(10.0, 300.0, size=n_normal) + 0.1),
        "is_fraud": 0
    }
    df_normal = pd.DataFrame(normal_data)
    
    # Adjust avg_amount_last_60s to be tightly coupled with normal transaction amount
    df_normal["avg_amount_last_60s"] = df_normal["amount"] * np.random.uniform(0.8, 1.2, size=n_normal)
    
    # 2. Generate fraudulent transactions (multi-pattern fraud vectors)
    fraud_data = []
    
    # Pattern A: High-value transaction spikes (credit card theft)
    n_pattern_a = n_anomalies // 3
    fraud_a = {
        "amount": np.random.uniform(1000.0, 5000.0, size=n_pattern_a),
        "transactions_per_ip_10s": np.random.poisson(lam=1.0, size=n_pattern_a) + 1,
        "transactions_per_user_60s": np.random.poisson(lam=1.0, size=n_pattern_a) + 1,
        "avg_amount_last_60s": np.random.uniform(30.0, 80.0, size=n_pattern_a),  # previous average was normal
        "transaction_velocity": 1.0 / (np.random.uniform(50.0, 300.0, size=n_pattern_a) + 0.1),
        "is_fraud": 1
    }
    fraud_data.append(pd.DataFrame(fraud_a))
    
    # Pattern B: High-frequency transaction bursts from the same IP (botnet attacks/credential stuffing)
    n_pattern_b = n_anomalies // 3
    fraud_b = {
        "amount": np.random.uniform(5.0, 50.0, size=n_pattern_b),
        "transactions_per_ip_10s": np.random.randint(15, 60, size=n_pattern_b),
        "transactions_per_user_60s": np.random.randint(10, 45, size=n_pattern_b),
        "avg_amount_last_60s": np.random.uniform(5.0, 50.0, size=n_pattern_b),
        "transaction_velocity": np.random.uniform(3.0, 10.0, size=n_pattern_b),  # very high velocity (multiple transactions per second)
        "is_fraud": 1
    }
    fraud_data.append(pd.DataFrame(fraud_b))
    
    # Pattern C: Rapid account takeover spending spikes
    n_pattern_c = n_anomalies - (n_pattern_a + n_pattern_b)
    fraud_c = {
        "amount": np.random.uniform(300.0, 900.0, size=n_pattern_c),
        "transactions_per_ip_10s": np.random.randint(5, 15, size=n_pattern_c),
        "transactions_per_user_60s": np.random.randint(8, 25, size=n_pattern_c),
        "avg_amount_last_60s": np.random.uniform(250.0, 800.0, size=n_pattern_c),
        "transaction_velocity": np.random.uniform(1.5, 5.0, size=n_pattern_c),
        "is_fraud": 1
    }
    fraud_data.append(pd.DataFrame(fraud_c))
    
    # Combine datasets
    df_fraud = pd.concat(fraud_data, ignore_index=True)
    df = pd.concat([df_normal, df_fraud], ignore_index=True)
    
    # Shuffle the dataset
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    return df

def train_model():
    """
    Generates synthetic data, trains an Isolation Forest model, evaluates performance,
    and serializes the model.
    """
    df = generate_synthetic_data()
    X = df[FEATURE_COLUMNS]
    y = df["is_fraud"]
    
    # IsolationForest configuration
    # Set contamination to correspond with known historical anomaly rate
    model = IsolationForest(
        n_estimators=150,
        max_samples="auto",
        contamination=0.04,
        random_state=42,
        n_jobs=-1
    )
    
    logger.info("Training Isolation Forest model...")
    model.fit(X)
    
    # Isolation Forest predict returns -1 for anomaly and 1 for normal
    # We map -1 -> 1 (fraud) and 1 -> 0 (legitimate)
    predictions = model.predict(X)
    y_pred = np.where(predictions == -1, 1, 0)
    
    # Print metrics to demonstrate model viability
    logger.info("Training evaluation results:")
    logger.info("\n" + classification_report(y, y_pred, target_names=["Legitimate", "Fraud"]))
    logger.info("Confusion Matrix:")
    logger.info("\n" + str(confusion_matrix(y, y_pred)))
    
    # Ensure parent dir exists
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    
    # Save model
    joblib.dump(model, MODEL_PATH)
    logger.info(f"Model saved successfully to: {MODEL_PATH}")

def load_model():
    """
    Loads and returns the serialized model.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run train_model() first.")
    return joblib.load(MODEL_PATH)

def predict(model, features: dict) -> tuple:
    """
    Generates predictions from raw feature dictionaries.
    
    Args:
        model: Trained Isolation Forest model.
        features (dict): Feature keys and values mapping to FEATURE_COLUMNS.
        
    Returns:
        tuple: (prediction_label: str ["fraud" | "legitimate"], anomaly_score: float)
    """
    # Order features correctly
    features_df = pd.DataFrame([features])[FEATURE_COLUMNS]
    
    # get anomaly score: decision_function returns negative values for anomalies (lower = more anomalous)
    score = float(model.decision_function(features_df)[0])
    
    # predict returns -1 for anomaly, 1 for normal
    pred = int(model.predict(features_df)[0])
    label = "fraud" if pred == -1 else "legitimate"
    
    return label, score

if __name__ == "__main__":
    train_model()
