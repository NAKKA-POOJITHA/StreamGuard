import os
import sys
import json
import time
import random
import logging
from datetime import datetime, timezone
import uuid

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Import configurations
try:
    from utils.config import (
        KAFKA_BOOTSTRAP_SERVERS,
        KAFKA_TOPIC,
        FALLBACK_STREAM_FILE,
        SIM_NUM_USERS,
        SIM_TICK_SPEED,
        SIM_FRAUD_PROBABILITY
    )
except ImportError:
    KAFKA_BOOTSTRAP_SERVERS = ["localhost:9092"]
    KAFKA_TOPIC = "transactions"
    FALLBACK_STREAM_FILE = "data/transactions_stream.jsonl"
    SIM_NUM_USERS = 2000
    SIM_TICK_SPEED = 0.3
    SIM_FRAUD_PROBABILITY = 0.03

# Static simulation metadata
LOCATIONS = [
    "New York, USA", "Los Angeles, USA", "San Francisco, USA", "Chicago, USA", "Miami, USA",
    "London, UK", "Paris, France", "Berlin, Germany", "Tokyo, Japan", "Sydney, Australia",
    "Mumbai, India", "Toronto, Canada", "São Paulo, Brazil", "Singapore, Singapore", "Cape Town, South Africa"
]

DEVICES = ["desktop", "mobile", "tablet", "smart_tv"]
PAYMENTS = ["credit_card", "debit_card", "paypal", "apple_pay", "bank_transfer"]

# Active user state cache to simulate realistic continuous behavior
user_profiles = {}

def get_or_create_user_profile(user_id: str):
    """
    Returns or initializes a user profile with static IP and location to preserve session affinity.
    """
    if user_id not in user_profiles:
        # Generate stable mock details
        ip_parts = [str(random.randint(1, 254)) for _ in range(4)]
        user_profiles[user_id] = {
            "ip_address": ".".join(ip_parts),
            "location": random.choice(LOCATIONS),
            "device_type": random.choice(DEVICES),
            "payment_method": random.choice(PAYMENTS)
        }
    return user_profiles[user_id]

def generate_random_ip() -> str:
    return ".".join(str(random.randint(1, 254)) for _ in range(4))

def create_base_transaction(user_id: str, amount: float, timestamp: str = None, location: str = None, ip_address: str = None) -> dict:
    """
    Assembles a standardized transaction dictionary.
    """
    profile = get_or_create_user_profile(user_id)
    return {
        "transaction_id": str(uuid.uuid4()),
        "user_id": user_id,
        "amount": round(amount, 2),
        "ip_address": ip_address if ip_address else profile["ip_address"],
        "timestamp": timestamp if timestamp else datetime.now(timezone.utc).isoformat(),
        "location": location if location else profile["location"],
        "device_type": profile["device_type"],
        "payment_method": profile["payment_method"]
    }

class KafkaStreamProducer:
    """
    Manages connections to Kafka, falling back gracefully to local file streams if unreachable.
    """
    def __init__(self):
        self.producer = None
        self.use_fallback = False
        
        logger.info(f"Connecting to Kafka brokers at {KAFKA_BOOTSTRAP_SERVERS}...")
        try:
            from kafka import KafkaProducer
            self.producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                acks="all",
                retries=3,
                request_timeout_ms=2000
            )
            # Fetch topics to force connection and verify cluster is alive
            # If broker is offline, this raises a KafkaError or timeout
            self.producer.partitions_for(KAFKA_TOPIC)
            logger.info(f"Successfully connected to Kafka. Streaming events to topic '{KAFKA_TOPIC}'...")
        except Exception as e:
            logger.warning(f"Could not initialize Kafka Producer ({e}). Falling back to local file streaming.")
            self.use_fallback = True
            # Prepare fresh stream file
            os.makedirs(os.path.dirname(FALLBACK_STREAM_FILE), exist_ok=True)
            if os.path.exists(FALLBACK_STREAM_FILE):
                os.remove(FALLBACK_STREAM_FILE)
            logger.info(f"Initialized fallback stream file: {FALLBACK_STREAM_FILE}")

    def send(self, transaction: dict):
        """
        Sends the transaction event to Kafka or appends to the fallback stream file.
        """
        if self.use_fallback:
            try:
                with open(FALLBACK_STREAM_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps(transaction) + "\n")
                logger.info(f"Fallback Stream | Sent {transaction['transaction_id']} (User: {transaction['user_id']}, Amt: ${transaction['amount']:.2f})")
            except Exception as e:
                logger.error(f"Failed to write transaction to fallback file: {e}")
        else:
            try:
                future = self.producer.send(KAFKA_TOPIC, transaction)
                # Wait up to 1 second for broker acknowledgment
                future.get(timeout=1.0)
                logger.info(f"Kafka Stream    | Sent {transaction['transaction_id']} (User: {transaction['user_id']}, Amt: ${transaction['amount']:.2f})")
            except Exception as ke:
                logger.error(f"Kafka transmission failed: {ke}. Switching immediately to file stream fallback.")
                self.use_fallback = True
                # Write current failed record to file stream
                self.send(transaction)

    def close(self):
        if self.producer:
            self.producer.close()
            logger.info("Kafka producer connection closed.")

def inject_fraud_patterns(producer: KafkaStreamProducer):
    """
    Generates and sends multi-signature transaction patterns that represent real fraud vectors.
    """
    fraud_type = random.choice([1, 2, 3, 4, 5])
    user_id = f"USR-{random.randint(1000, 1000 + SIM_NUM_USERS)}"
    
    if fraud_type == 1:
        # Pattern 1: High-value transaction spike (e.g. credit card skimming cash-out)
        logger.info(f"🔥 [Simulation Alert] Injecting Fraud Pattern 1: High-value spike for user {user_id}")
        amount = random.uniform(1500.0, 5000.0)
        tx = create_base_transaction(user_id, amount)
        producer.send(tx)
        
    elif fraud_type == 2:
        # Pattern 2: Transaction bursts from the same user/IP (bot checkout attack)
        logger.info(f"🔥 [Simulation Alert] Injecting Fraud Pattern 2: High-velocity burst for user {user_id}")
        burst_ip = generate_random_ip()
        for i in range(random.randint(6, 12)):
            tx = create_base_transaction(
                user_id=user_id,
                amount=random.uniform(10.0, 50.0),
                ip_address=burst_ip,
                timestamp=datetime.now(timezone.utc).isoformat()
            )
            producer.send(tx)
            time.sleep(0.08)  # Rapid ticks (80ms spacing)
            
    elif fraud_type == 3:
        # Pattern 3: Repeated IP abuse (multiple accounts accessed from the same IP)
        shared_ip = generate_random_ip()
        logger.info(f"🔥 [Simulation Alert] Injecting Fraud Pattern 3: Shared IP credential stuffing/botnet from {shared_ip}")
        for _ in range(random.randint(5, 10)):
            random_user = f"USR-{random.randint(1000, 1000 + SIM_NUM_USERS)}"
            tx = create_base_transaction(
                user_id=random_user,
                amount=random.uniform(5.0, 80.0),
                ip_address=shared_ip,
                timestamp=datetime.now(timezone.utc).isoformat()
            )
            producer.send(tx)
            time.sleep(0.1)
            
    elif fraud_type == 4:
        # Pattern 4: Account Takeover spending rampup (rapid escalating spending)
        logger.info(f"🔥 [Simulation Alert] Injecting Fraud Pattern 4: Account Takeover spending velocity rampup for user {user_id}")
        for i in range(5):
            escalated_amount = 300.0 + (i * 150.0)  # $300 -> $450 -> $600...
            tx = create_base_transaction(
                user_id=user_id,
                amount=escalated_amount,
                timestamp=datetime.now(timezone.utc).isoformat()
            )
            producer.send(tx)
            time.sleep(0.25)
            
    elif fraud_type == 5:
        # Pattern 5: Impossible geography anomaly (same user ID, geographic conflict in seconds)
        logger.info(f"🔥 [Simulation Alert] Injecting Fraud Pattern 5: Impossible geographic travel velocity for user {user_id}")
        
        # Transaction A: New York
        tx_a = create_base_transaction(
            user_id=user_id,
            amount=random.uniform(10.0, 100.0),
            location="New York, USA",
            timestamp=datetime.now(timezone.utc).isoformat()
        )
        producer.send(tx_a)
        
        time.sleep(0.2)  # 200 milliseconds later
        
        # Transaction B: Tokyo
        tx_b = create_base_transaction(
            user_id=user_id,
            amount=random.uniform(50.0, 150.0),
            location="Tokyo, Japan",
            timestamp=datetime.now(timezone.utc).isoformat()
        )
        producer.send(tx_b)

def main():
    logger.info("Initializing StreamGuard AI Transaction Stream Generator...")
    stream_client = KafkaStreamProducer()
    
    try:
        while True:
            # Check if we should inject fraud
            if random.random() < SIM_FRAUD_PROBABILITY:
                inject_fraud_patterns(stream_client)
            else:
                # Generate a normal transaction event
                user_id = f"USR-{random.randint(1000, 1000 + SIM_NUM_USERS)}"
                amount = random.uniform(5.0, 150.0)
                tx = create_base_transaction(user_id, amount)
                stream_client.send(tx)
                
            time.sleep(SIM_TICK_SPEED)
            
    except KeyboardInterrupt:
        logger.info("Simulator interrupted by user.")
    finally:
        stream_client.close()
        logger.info("Simulation halted.")

if __name__ == "__main__":
    main()
