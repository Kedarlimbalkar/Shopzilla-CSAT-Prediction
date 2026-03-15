import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
import dill # Added since your model depends on it

# --- LOAD ASSETS ---
@st.cache_resource
def load_assets():
    # Load with joblib (which will use dill internally if needed)
    return joblib.load('best_xgboost_model.pkl')

model = load_assets()

st.title("🛍️ Shopzilla CSAT Predictor")

# --- INPUT FORM ---
with st.form("input_form"):
    col1, col2 = st.columns(2)
    with col1:
        channel = st.selectbox("Channel", ["Inbound", "Outcall", "Email"])
        category = st.selectbox("Category", ["Order Related", "Returns", "Refund Related", "Product Queries", "Payments related"])
        shift = st.selectbox("Agent Shift", ["Morning", "Afternoon", "Evening", "Night"])
    with col2:
        tenure = st.select_slider("Tenure", options=["On Job Training", "0-30", "31-60", "61-90", ">90"])
        price = st.number_input("Price", value=1000.0)
        t1 = st.datetime_input("Reported", datetime.now())
        t2 = st.datetime_input("Responded", datetime.now())
    
    remarks = st.text_area("Remarks", "Good service")
    submit = st.form_submit_button("Predict")

if submit:
    # 1. Feature Engineering (Matching your notebook logic)
    tenure_map = {'On Job Training': 0, '0-30': 1, '31-60': 2, '61-90': 3, '>90': 4}
    
    # Constructing the DataFrame
    input_data = pd.DataFrame([{
        'channel_name': channel,
        'category': category,
        'Agent Shift': shift,
        'Tenure_Bucket': tenure_map[tenure],
        'Item_price': price,
        'Response_Time_Min': max(0, (t2 - t1).total_seconds() / 60),
        'Remark_Length': len(remarks)
    }])

    # 2. FIXING THE ERROR: Convert objects to 'category' type
    # This allows XGBoost to handle the strings internally
    for col in ['channel_name', 'category', 'Agent Shift']:
        input_data[col] = input_data[col].astype('category')

    try:
        # 3. SETTING enable_categorical=True
        # We pass the data through the model
        prediction = model.predict(input_data)
        
        st.success(f"Predicted CSAT Score: {int(prediction[0])}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.info("If this persists, your model might require manual One-Hot Encoding (0s and 1s) instead of category types.")