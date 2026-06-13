import os
import sys
import time
import pandas as pd
import streamlit as st

# Import configurations
try:
    from utils.config import FLAGGED_TRANSACTIONS_CSV
except ImportError:
    FLAGGED_TRANSACTIONS_CSV = "outputs/flagged_transactions.csv"

# Page layout configuration
st.set_page_config(
    page_title="StreamGuard AI - Real-Time Fraud Monitor",
    page_icon="🛡️",
    layout="wide"
)

# Custom Premium Styling
st.markdown("""
<style>
    /* Gradient headers */
    .main-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-size: 38px;
        font-weight: 800;
        background: linear-gradient(135deg, #00FFCC, #0099FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2px;
    }
    .subtitle {
        font-size: 16px;
        color: #A0AEC0;
        margin-bottom: 25px;
    }
    /* Metric Card styling overrides */
    [data-testid="stMetricValue"] {
        font-weight: 700 !important;
        font-family: 'Inter', sans-serif;
    }
    /* Clean alert banners */
    .fraud-banner {
        padding: 10px;
        background-color: rgba(255, 75, 75, 0.15);
        border-left: 5px solid #FF4B4B;
        border-radius: 4px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

def load_data():
    """
    Reads the output CSV containing processed transactions and returns a DataFrame.
    """
    if not os.path.exists(FLAGGED_TRANSACTIONS_CSV):
        return None
    try:
        # Load and parse datetime
        df = pd.read_csv(FLAGGED_TRANSACTIONS_CSV)
        if df.empty:
            return None
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    except Exception:
        return None

def main():
    # Header Section
    st.markdown('<div class="main-title">🛡️ StreamGuard AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Real-Time Fraud Detection & Streaming Analytics Pipeline</div>', unsafe_allow_html=True)

    # Sidebar settings
    st.sidebar.header("Pipeline Controls")
    auto_refresh = st.sidebar.checkbox("Enable Auto-Refresh (5s)", value=True)
    
    # Check if data exists
    df = load_data()
    
    if df is None:
        st.info("👋 **Waiting for live stream data...**")
        st.markdown("""
        ### How to get started:
        1. **Start the FastAPI Inference API**:
           ```bash
           uvicorn app:app --reload
           ```
        2. **Start the Streaming Feature Processor**:
           ```bash
           python processor.py
           ```
        3. **Start the Transaction Simulator**:
           ```bash
           python simulator.py
           ```
        The pipeline will automatically populate the dashboard metrics as transactions occur.
        """)
        
        # Simple manual refresh button on empty state
        if st.button("Check for Data"):
            st.rerun()
            
        # Add small sleeping loop if auto-refresh is active
        if auto_refresh:
            time.sleep(5)
            st.rerun()
        return

    # --- Calculations ---
    total_tx = len(df)
    fraud_df = df[df["prediction"] == "fraud"]
    fraud_count = len(fraud_df)
    fraud_rate = (fraud_count / total_tx) * 100.0 if total_tx > 0 else 0.0
    
    # Calculate average API latency (ignoring connection errors)
    valid_latency = df[df["api_latency_ms"] > 0]
    avg_latency = valid_latency["api_latency_ms"].mean() if not valid_latency.empty else 0.0

    # --- KPI Cards Section ---
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    
    with kpi1:
        st.metric(label="Total Transactions Processed", value=f"{total_tx:,}")
        
    with kpi2:
        st.metric(
            label="Flagged Fraud Alerts", 
            value=f"{fraud_count:,}",
            delta=f"{fraud_count} anomalous" if fraud_count > 0 else None,
            delta_color="inverse"
        )
        
    with kpi3:
        st.metric(
            label="Pipeline Fraud Rate", 
            value=f"{fraud_rate:.2f}%",
            delta="- Normal Range" if fraud_rate < 5 else "+ Elevated Risk" if fraud_rate >= 5 else None,
            delta_color="off" if fraud_rate < 5 else "inverse"
        )
        
    with kpi4:
        st.metric(
            label="Avg Inference Latency", 
            value=f"{avg_latency:.2f} ms",
            delta="Target: < 20 ms"
        )

    st.markdown("---")

    # --- Charts Layout ---
    chart_col1, chart_col2 = st.columns([2, 1])

    with chart_col1:
        st.subheader("Transaction Volume & Fraud Trends Over Time")
        # Resample data by 5-second intervals to plot volumes
        df_time = df.set_index("timestamp").sort_index()
        
        # Calculate counts of normal vs fraud
        df_time["is_fraud_numeric"] = (df_time["prediction"] == "fraud").astype(int)
        df_time["is_legit_numeric"] = (df_time["prediction"] == "legitimate").astype(int)
        
        resampled = df_time.resample("5s").agg({
            "is_legit_numeric": "sum",
            "is_fraud_numeric": "sum"
        }).rename(columns={
            "is_legit_numeric": "Legitimate",
            "is_fraud_numeric": "Fraud"
        })
        
        st.area_chart(resampled, height=260)

    with chart_col2:
        st.subheader("Distribution Breakdown")
        # Visualizing clean vs fraud ratio
        pred_counts = df["prediction"].value_counts().reset_index()
        pred_counts.columns = ["Status", "Count"]
        st.bar_chart(data=pred_counts, x="Status", y="Count", color="#0099FF", height=260)

    st.markdown("---")

    # --- Bottom Metrics: Location & Payment Distribution ---
    bottom_col1, bottom_col2 = st.columns(2)
    
    with bottom_col1:
        st.subheader("Anomalies by Location")
        if fraud_count > 0:
            loc_counts = fraud_df["location"].value_counts().reset_index()
            loc_counts.columns = ["Location", "Fraud Count"]
            st.bar_chart(loc_counts, x="Location", y="Fraud Count", color="#FF4B4B", height=200)
        else:
            st.info("No anomalies recorded to display local stats.")

    with bottom_col2:
        st.subheader("Anomalies by Payment Method")
        if fraud_count > 0:
            payment_counts = fraud_df["payment_method"].value_counts().reset_index()
            payment_counts.columns = ["Payment Method", "Fraud Count"]
            st.bar_chart(payment_counts, x="Payment Method", y="Fraud Count", color="#FF9900", height=200)
        else:
            st.info("No anomalies recorded to display payment stats.")

    st.markdown("---")

    # --- Recent Alerts Table ---
    st.subheader("🚨 Real-Time Fraud Alerts (Latest Anomalies)")
    if fraud_count > 0:
        # Sort fraud dataframe by timestamp descending
        latest_fraud = fraud_df.sort_values(by="timestamp", ascending=False).head(10)
        
        # Subset columns for cleaner display
        display_cols = [
            "transaction_id", "user_id", "amount", "ip_address", 
            "timestamp", "location", "payment_method", "score"
        ]
        latest_fraud_display = latest_fraud[display_cols].copy()
        latest_fraud_display["amount"] = latest_fraud_display["amount"].map(lambda x: f"${x:.2f}")
        latest_fraud_display["score"] = latest_fraud_display["score"].map(lambda x: f"{x:.4f}")
        
        # Display as a dataframe
        st.dataframe(latest_fraud_display, use_container_width=True)
    else:
        st.success("No fraud events flagged. The pipeline is running clean!")

    # Auto-refresh loop
    if auto_refresh:
        time.sleep(5)
        st.rerun()

if __name__ == "__main__":
    main()
