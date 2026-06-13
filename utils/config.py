import os
from pathlib import Path

# Resolve project root and subdirectories dynamically
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Ensure system folders exist immediately upon import
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Kafka configuration
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092").split(",")
KAFKA_TOPIC = "transactions"
KAFKA_CONSUMER_GROUP = "streamguard-processors"

# FastAPI service configuration
FASTAPI_HOST = "127.0.0.1"
FASTAPI_PORT = 8000
FASTAPI_URL = f"http://{FASTAPI_HOST}:{FASTAPI_PORT}/predict"

# Paths to models and streams
MODEL_PATH = str(MODELS_DIR / "model.pkl")
FLAGGED_TRANSACTIONS_CSV = str(OUTPUTS_DIR / "flagged_transactions.csv")
FALLBACK_STREAM_FILE = str(DATA_DIR / "transactions_stream.jsonl")

# Simulation config
SIM_NUM_USERS = 2000
SIM_TICK_SPEED = 0.3  # Interval in seconds between transaction generations
SIM_FRAUD_PROBABILITY = 0.03  # 3% chance of injecting a specific fraud pattern per iteration
