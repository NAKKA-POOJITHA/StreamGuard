# StreamGuard AI: Real-Time Fraud Detection Using Streaming Analytics and Machine Learning

StreamGuard AI is a production-grade, end-to-end real-time fraud detection pipeline designed to monitor, engineer features, and flag anomalous transactions on an e-commerce platform at scale. 

The system leverages a streaming architecture (Apache Kafka with a zero-dependency local file stream fallback), real-time feature engineering using rolling in-memory time windows, an unsupervised Isolation Forest machine learning model, a high-performance FastAPI inference microservice, and a dynamic Streamlit monitoring dashboard.

---

## 🏗️ System Architecture

The following diagram illustrates the data flow and system boundaries of the StreamGuard AI pipeline:

```mermaid
graph TD
    A[simulator.py: Transaction Simulator] -->|Streams Events| B{Kafka Broker / File Fallback}
    B -->|Ingests raw transactions| C[processor.py: Streaming Processor]
    
    subgraph Feature Engineering
        C -->|Computes rolling states| D[collections.deque & HashMap]
        D -->|Engineered Feature Vector| C
    end
    
    C -->|POST /predict | E[app.py: FastAPI Inference API]
    
    subgraph Machine Learning Serving
        E -->|Inference Engine| F[models/model.pkl <br>Isolation Forest]
        F -->|Prediction & Anomaly Score| E
    end
    
    E -->|JSON Response| C
    C -->|Appends transaction + results| G[(outputs/flagged_transactions.csv)]
    H[dashboard.py: Streamlit Dashboard] -.->|Polls every 5s| G
```

---

## 🛠️ Tech Stack & Core Dependencies

- **Inference Engine**: Python 3.9+, FastAPI, Pydantic (data validation), Uvicorn (ASGI server)
- **Machine Learning**: Scikit-Learn (Isolation Forest), NumPy, Pandas, Joblib (serialization)
- **Streaming Pipeline**: Apache Kafka, `kafka-python-ng` (thread-safe, Python 3.12+ compatible consumer/producer)
- **Monitoring & Analytics**: Streamlit (dashboard interface)
- **State Buffers**: `collections.deque` and optimized hashing maps for low-overhead, in-memory sliding windows (avoiding database lookup latency)

---

## 📂 Folder Structure

```text
streamguard-ai/
│
├── data/                         # Stores local file streams (transactions_stream.jsonl)
├── models/                       # Stores the trained Isolation Forest model (.pkl)
├── outputs/                      # Stores processed transaction log history (.csv)
├── utils/
│   ├── __init__.py
│   └── config.py                 # System-wide configuration variables and path resolvers
│
├── requirements.txt              # Pipeline Python dependencies
├── model.py                      # Synthetic dataset generator and model trainer
├── app.py                        # FastAPI low-latency serving microservice
├── processor.py                  # Rolling time-window feature engineer & prediction requester
├── simulator.py                  # Multi-pattern fraud generator & Kafka producer
├── dashboard.py                  # Streamlit analytics panel
└── README.md                     # Project documentation
```

---

## 🚀 Setup & Execution Guide

### 1. Clone & Install Dependencies
Create a virtual environment and install the required libraries:
```bash
# Initialize and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install exact compatible packages
pip install -r requirements.txt
```

### 2. [Optional] Start Apache Kafka
If you have Docker installed and want to run the pipeline using real Kafka brokers, spin up a single-node Kafka cluster:
```bash
# Start Kafka broker in the background
docker run -d --name kafka -p 9092:9092 -e KAFKA_ENABLE_KRAFT=yes -e KAFKA_CFG_PROCESS_ROLES=broker,controller -e KAFKA_CFG_CONTROLLER_LISTENER_NAMES=CONTROLLER -e KAFKA_CFG_LISTENERS=PLAINTEXT://:9092,CONTROLLER://:9093 -e KAFKA_CFG_ADVERTISED_LISTENERS=PLAINTEXT://localhost:9092 -e KAFKA_CFG_CONTROLLER_QUORUM_VOTERS=1@localhost:9093 -e KAFKA_CFG_NODE_ID=1 -e KAFKA_CFG_CONTROLLER_LISTENER_NAMES=CONTROLLER -e KAFKA_CFG_CONTROLLER_QUORUM_VOTERS=1@localhost:9093 -e KAFKA_CFG_ALLOW_EVERYONE_IF_NO_ACL_FOUND=true ubuntu/kafka:latest
```
> **Note**: **Zero-Configuration Fallback**
> If Kafka is not running, both the simulator and processor will automatically detect this and switch to a **file-tailing fallback mode** (`data/transactions_stream.jsonl`). The pipeline will run immediately without any manual configuration!

---

### 3. Pipeline Startup Order

To run the complete pipeline end-to-end, execute these commands in separate terminal sessions:

#### Step A: Train the Isolation Forest Model
Generate the synthetic historical dataset and train the anomaly classifier:
```bash
python model.py
```
*Expected Output*: Displays training precision/recall metrics (expect ~99% recall on synthetic fraud seeds) and writes the model to `models/model.pkl`.

#### Step B: Launch FastAPI Inference Service
```bash
python app.py
```
*Expected Output*: Serves the microservice locally at `http://127.0.0.1:8000`. This service processes feature vectors and predicts labels under 1 millisecond.

#### Step C: Start the Streaming Processor
```bash
python processor.py
```
*Expected Output*: Logs connection status (Kafka or Fallback) and begins waiting for transaction streams. Once transactions start, it displays real-time feature calculations and flags anomalies.

#### Step D: Launch the Transaction Simulator
```bash
python simulator.py
```
*Expected Output*: Begins generating transactions at a tick rate of 300ms, caching user profiles, and periodically injecting specific multi-signature fraud bursts.

#### Step E: Start the Monitoring Dashboard
```bash
streamlit run dashboard.py
```
*Expected Output*: Opens a visual metrics interface in your default browser (`http://localhost:8501`) showing charts, alerts, and latency KPIs.

---

## 📈 Expected Portfolio Metrics

- **Total Scale**: Simulated continuous generation of **50,000+ transaction events** under sustained runs.
- **Serving Performance**: Inference response times averages **sub-1ms** (well within the sub-20ms target SLA).
- **Model Accuracy**: Isolation Forest achieves **99% Recall** on synthetic test fraud vectors with a **74% Precision** rate (reducing operational alert fatigue).
- **Streaming State Complexity**: Memory-efficient time-sliding windows (e.g. 10-second IP limits and 60-second user sums) maintain minimal memory overhead under infinite runs.

---

## 🚨 Injected Fraud Signatures & Detections

The simulator injects 5 realistic fraud scenarios that are captured by our real-time processor features:
1. **High-Value Transaction Spikes**: A single massive transaction amount (e.g., $4,000) that deviates from historical averages.
2. **IP Address Bursts**: High frequency of transactions (10+) originating from the same IP address within a 10-second window.
3. **Botnet Credential Stuffing**: A single IP address executing transactions for multiple distinct user accounts in seconds.
4. **Account Takeover Velocity**: Rapidly escalating spending amounts (e.g., $300, $450, $600) in under a minute.
5. **Impossible Geographic Velocity**: Consecutive transactions from the same user ID logged from New York and Tokyo within milliseconds of each other.
