import os
import sys
import json
import time
import csv
import logging
from collections import deque
import requests
import numpy as np
from dateutil.parser import parse as parse_date

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Import configuration details
try:
    from utils.config import (
        KAFKA_BOOTSTRAP_SERVERS,
        KAFKA_TOPIC,
        KAFKA_CONSUMER_GROUP,
        FASTAPI_URL,
        FLAGGED_TRANSACTIONS_CSV,
        FALLBACK_STREAM_FILE
    )
except ImportError:
    # Manual fallback defaults
    KAFKA_BOOTSTRAP_SERVERS = ["localhost:9092"]
    KAFKA_TOPIC = "transactions"
    KAFKA_CONSUMER_GROUP = "streamguard-processors"
    FASTAPI_URL = "http://127.0.0.1:8000/predict"
    FLAGGED_TRANSACTIONS_CSV = "outputs/flagged_transactions.csv"
    FALLBACK_STREAM_FILE = "data/transactions_stream.jsonl"

# Dynamic state tracking buffers
# We store timestamps of transactions to track transaction frequency windows
ip_windows = {}          # ip_address -> deque of epoch timestamps
user_windows = {}        # user_id -> deque of tuples (epoch timestamp, amount)
user_last_timestamp = {} # user_id -> last epoch timestamp
global_amounts = deque(maxlen=1000) # Global rolling window of amounts to compute Z-score

def check_kafka_available() -> bool:
    """
    Checks if Kafka broker is reachable.
    """
    try:
        from kafka import KafkaConsumer
        logger.info(f"Checking Kafka availability at {KAFKA_BOOTSTRAP_SERVERS}...")
        # Brief connection test
        consumer = KafkaConsumer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            request_timeout_ms=1500,
            client_id="health-check"
        )
        consumer.topics()
        consumer.close()
        return True
    except Exception as e:
        logger.warning(f"Kafka connection test failed: {e}")
        return False

def process_transaction(tx: dict):
    """
    Processes a single transaction dict: extracts event attributes, engineers features,
    makes an API inference call, and appends the result to the CSV store.
    """
    try:
        tx_id = tx["transaction_id"]
        user_id = tx["user_id"]
        amount = float(tx["amount"])
        ip = tx["ip_address"]
        timestamp_str = tx["timestamp"]
        location = tx["location"]
        device = tx["device_type"]
        payment = tx["payment_method"]
        
        # Parse timestamp string to Unix epoch
        try:
            tx_time = parse_date(timestamp_str).timestamp()
        except Exception:
            tx_time = time.time()
            
        # --- 1. Real-time Feature Engineering ---
        
        # Feature A: Transactions per IP in last 10 seconds
        if ip not in ip_windows:
            ip_windows[ip] = deque()
        ip_deque = ip_windows[ip]
        # Remove timestamps older than 10 seconds relative to the current transaction
        while ip_deque and ip_deque[0] < tx_time - 10:
            ip_deque.popleft()
        ip_deque.append(tx_time)
        tx_per_ip_10s = float(len(ip_deque))
        
        # Feature B: Transactions per user and average amount in last 60 seconds
        if user_id not in user_windows:
            user_windows[user_id] = deque()
        user_deque = user_windows[user_id]
        # Remove tuples older than 60 seconds
        while user_deque and user_deque[0][0] < tx_time - 60:
            user_deque.popleft()
            
        if len(user_deque) > 0:
            avg_amount_60s = float(sum(item[1] for item in user_deque) / len(user_deque))
        else:
            avg_amount_60s = amount
            
        user_deque.append((tx_time, amount))
        tx_per_user_60s = float(len(user_deque))
        
        # Feature C: Transaction Velocity
        # Measured as 1.0 / (seconds_since_last_tx + 0.1). If first transaction, velocity = 0.0
        if user_id in user_last_timestamp:
            time_diff = tx_time - user_last_timestamp[user_id]
            time_diff = max(0.001, time_diff)  # prevent division by zero/negatives
            velocity = 1.0 / (time_diff + 0.1)
        else:
            velocity = 0.0
        user_last_timestamp[user_id] = tx_time
        
        # Feature D: Global Transaction Amount Z-score (using last 1000 events)
        if len(global_amounts) >= 5:
            mean = float(np.mean(global_amounts))
            std = float(np.std(global_amounts))
            z_score = (amount - mean) / (std + 1e-5)
        else:
            z_score = 0.0
        global_amounts.append(amount)
        
        # --- 2. Assemble Request Payload ---
        features = {
            "amount": amount,
            "transactions_per_ip_10s": tx_per_ip_10s,
            "transactions_per_user_60s": tx_per_user_60s,
            "avg_amount_last_60s": avg_amount_60s,
            "transaction_velocity": velocity
        }
        
        # --- 3. Query Inference Service ---
        start_api = time.perf_counter()
        prediction = "error"
        score = 0.0
        api_latency_ms = 0.0
        
        try:
            res = requests.post(FASTAPI_URL, json=features, timeout=1.5)
            if res.status_code == 200:
                res_data = res.json()
                prediction = res_data["prediction"]
                score = res_data["score"]
                api_latency_ms = res_data["latency_ms"]
            else:
                logger.error(f"Inference API error (HTTP {res.status_code}): {res.text}")
        except requests.exceptions.RequestException as exc:
            logger.error(f"Failed to connect to FastAPI inference server: {exc}. Verify that app.py is running.")
            
        processor_latency = (time.perf_counter() - start_api) * 1000.0
        
        # --- 4. Append Result to CSV Store ---
        file_exists = os.path.exists(FLAGGED_TRANSACTIONS_CSV)
        os.makedirs(os.path.dirname(FLAGGED_TRANSACTIONS_CSV), exist_ok=True)
        
        row = {
            "transaction_id": tx_id,
            "user_id": user_id,
            "amount": amount,
            "ip_address": ip,
            "timestamp": timestamp_str,
            "location": location,
            "device_type": device,
            "payment_method": payment,
            "transactions_per_ip_10s": tx_per_ip_10s,
            "transactions_per_user_60s": tx_per_user_60s,
            "avg_amount_last_60s": round(avg_amount_60s, 2),
            "amount_z_score": round(z_score, 4),
            "transaction_velocity": round(velocity, 4),
            "prediction": prediction,
            "score": round(score, 4),
            "api_latency_ms": round(api_latency_ms, 2),
            "processor_latency_ms": round(processor_latency, 2)
        }
        
        with open(FLAGGED_TRANSACTIONS_CSV, "a", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
            
        # Highlight fraud alerts with visual formatting in console logs
        log_msg = (
            f"TX: {tx_id} | User: {user_id} | Amount: ${amount:<7.2f} | "
            f"IP_10s: {tx_per_ip_10s:<3.0f} | User_60s: {tx_per_user_60s:<3.0f} | Velocity: {velocity:<6.2f} | "
            f"RESULT: {prediction.upper():<10} (score={score:+.4f}) [Lat: {api_latency_ms:.1f}ms]"
        )
        if prediction == "fraud":
            logger.warning(f"[FRAUD DETECTED] {log_msg}")
        else:
            logger.info(f"[CLEAN] {log_msg}")
            
    except Exception as e:
        logger.exception(f"Error processing transaction: {e}")

def run_kafka_consumer():
    """
    Runs the processor in Kafka mode.
    """
    from kafka import KafkaConsumer
    logger.info(f"Initializing Kafka Consumer for topic '{KAFKA_TOPIC}'...")
    try:
        consumer = KafkaConsumer(
            KAFKA_TOPIC,
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            group_id=KAFKA_CONSUMER_GROUP,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            auto_offset_reset="latest"
        )
        logger.info("Kafka consumer successfully registered. Starting streaming processing...")
        for message in consumer:
            process_transaction(message.value)
    except Exception as e:
        logger.error(f"Kafka consumer runtime failure: {e}")
        sys.exit(1)

def run_file_tailer():
    """
    Runs the processor in fallback mode, tailing a local JSON lines file in real-time.
    """
    logger.info("Initializing File Tailer stream processor...")
    
    # Wait for the simulator to create the stream file
    while not os.path.exists(FALLBACK_STREAM_FILE):
        logger.info(f"Waiting for local stream file '{FALLBACK_STREAM_FILE}' to be generated by simulator...")
        time.sleep(2.0)
        
    logger.info(f"Found stream file: {FALLBACK_STREAM_FILE}. Tailing events in real-time...")
    
    with open(FALLBACK_STREAM_FILE, "r", encoding="utf-8") as f:
        # Move pointer to the end of the file so we only consume new transactions (replicating streaming)
        f.seek(0, os.SEEK_END)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.05) # Small sleep to avoid CPU spinning
                continue
            
            line_str = line.strip()
            if not line_str:
                continue
                
            try:
                tx = json.loads(line_str)
                process_transaction(tx)
            except Exception as pe:
                logger.error(f"Failed to parse JSON line from stream: {pe}")

def main():
    logger.info("Starting StreamGuard AI Feature Engineering & Processor Service...")
    
    # Try connecting to Kafka first. Fallback to file streaming if unavailable.
    if check_kafka_available():
        logger.info("Kafka Broker detected. Initiating streaming connection...")
        run_kafka_consumer()
    else:
        logger.warning("Kafka broker unreachable at localhost:9092. Falling back to local file-tailing stream.")
        run_file_tailer()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Processor shutdown gracefully.")
        sys.exit(0)
