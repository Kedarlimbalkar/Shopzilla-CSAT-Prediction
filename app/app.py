import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

MODEL_PATH = "models/csat_xgb.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.set_page_config(page_title="Shopzilla CSAT Predictor", page_icon="🛍️")
st.title("🛍️ Shopzilla CSAT Predictor")
st.caption(
    "Predicts a customer's satisfaction score (1-5) for a support ticket "
    "based on channel, category, agent tenure, and response time."
)

with st.form("input_form"):
    col1, col2 = st.columns(2)
    with col1:
        channel = st.selectbox("Channel", ["Inbound", "Outcall", "Email"])
        category = st.selectbox(
            "Category",
            ["Order Related", "Returns", "Refund Related", "Product Queries", "Payments related"],
        )
        shift = st.selectbox("Agent Shift", ["Morning", "Afternoon", "Evening", "Night"])
    with col2:
        tenure = st.select_slider(
            "Agent Tenure", options=["On Job Training", "0-30", "31-60", "61-90", ">90"]
        )
        price = st.number_input("Item Price", value=1000.0, min_value=0.0)
        reported_at = st.time_input("Issue reported at", datetime.now().time())
        responded_at = st.time_input("Issue responded at", datetime.now().time())

    remarks = st.text_area("Customer Remarks", "Good service")
    submit = st.form_submit_button("Predict CSAT")

if submit:
    today = datetime.now().date()
    t1 = datetime.combine(today, reported_at)
    t2 = datetime.combine(today, responded_at)
    response_minutes = max(0.0, (t2 - t1).total_seconds() / 60)

    input_data = pd.DataFrame(
        [
            {
                "channel_name": channel,
                "category": category,
                "Tenure Bucket": tenure,
                "Agent Shift": shift,
                "Item_price": price,
                "Response_Time_Min": response_minutes,
                "Remark_Length": len(remarks),
            }
        ]
    )
    for col in ["channel_name", "category", "Tenure Bucket", "Agent Shift"]:
        input_data[col] = input_data[col].astype("category")

    try:
        prediction = int(model.predict(input_data)[0]) + 1  # back to 1-5 scale
        st.success(f"Predicted CSAT Score: {prediction} / 5")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
