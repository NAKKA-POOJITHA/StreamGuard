import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from model import load_model, predict
from utils.config import MODEL_PATH, FASTAPI_HOST, FASTAPI_PORT

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Global model container
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages API lifespan. Loads the trained model on startup.
    """
    global model
    logger.info("Initializing StreamGuard FastAPI Inference Service...")
    try:
        model = load_model()
        logger.info(f"Isolation Forest model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        logger.warning(f"Could not load model during startup ({e}). Will attempt to load dynamically on first prediction request.")
    
    yield
    logger.info("Shutting down StreamGuard FastAPI Inference Service...")

# Create FastAPI app
app = FastAPI(
    title="StreamGuard AI - Real-Time Fraud Detection Inference Engine",
    description="Microservice for low-latency transaction fraud detection.",
    version="1.0.0",
    lifespan=lifespan
)

# Input transaction features schema
class TransactionRequest(BaseModel):
    amount: float = Field(..., description="The transaction amount in USD.", example=120.50)
    transactions_per_ip_10s: float = Field(..., description="Number of transactions from this IP in the last 10 seconds.", example=3.0)
    transactions_per_user_60s: float = Field(..., description="Number of transactions for this user in the last 60 seconds.", example=6.0)
    avg_amount_last_60s: float = Field(..., description="Average amount of transactions for this user in the last 60 seconds.", example=85.0)
    transaction_velocity: float = Field(..., description="Rate of transactions (1.0 / (seconds_since_last_tx + 0.1)).", example=0.8)

# Output prediction response schema
class TransactionResponse(BaseModel):
    prediction: str = Field(..., description="The classification prediction: 'fraud' or 'legitimate'.")
    score: float = Field(..., description="Decision function anomaly score (negative = anomaly).")
    latency_ms: float = Field(..., description="Inference latency in milliseconds.")

@app.post("/predict", response_model=TransactionResponse)
async def predict_transaction(req: TransactionRequest):
    """
    Performs real-time anomaly detection inference on live transaction features.
    """
    global model
    
    # Try dynamic loading if model is not loaded yet (e.g. trained after server started)
    if model is None:
        try:
            model = load_model()
            logger.info("Isolation Forest model dynamically loaded.")
        except Exception as e:
            logger.error(f"Inference called but model is unavailable: {e}")
            raise HTTPException(
                status_code=503,
                detail="ML inference engine is not ready. Please train the model using model.py first."
            )
            
    start_time = time.perf_counter()
    try:
        # Convert request to simple dict compatible with predict helper
        feature_dict = req.model_dump()
        
        # Execute prediction
        prediction, score = predict(model, feature_dict)
        
        # Calculate inference time in milliseconds
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        
        logger.info(f"Processed prediction: amount=${req.amount:.2f} -> {prediction} (score={score:.4f}) in {latency_ms:.2f}ms")
        
        return TransactionResponse(
            prediction=prediction,
            score=round(score, 4),
            latency_ms=round(latency_ms, 2)
        )
    except Exception as e:
        logger.exception("Prediction calculation error.")
        raise HTTPException(
            status_code=500,
            detail=f"Inference execution failed: {str(e)}"
        )

@app.get("/health")
async def health():
    """
    Health check endpoint.
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

if __name__ == "__main__":
    import uvicorn
    # Start ASGI server
    uvicorn.run("app:app", host=FASTAPI_HOST, port=FASTAPI_PORT, reload=False)
