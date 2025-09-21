import streamlit as st
import requests
import numpy as np

st.set_page_config(page_title="Breast Cancer Predictor", layout="centered")

st.title("Breast Cancer Predictor (demo)")

st.markdown(
    """
    Enter the features for a single sample as a comma-separated list of numbers.
    The model expects **30 features** (Breast Cancer dataset feature order from scikit-learn).
    Example:
    `17.99,10.38,122.8,1001.0,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019.0,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189`
    """
)

api_host = st.text_input("API base URL", value="http://api:8000")  # when in docker-compose, service name is "api"
features_text = st.text_area("Features (comma-separated)", height=120)

if st.button("Predict"):
    if not features_text.strip():
        st.error("Please provide comma-separated feature values.")
    else:
        try:
            parts = [float(x.strip()) for x in features_text.split(",") if x.strip() != ""]
        except Exception as e:
            st.error(f"Error parsing features: {e}")
        else:
            payload = {"data": parts}
            try:
                url = api_host.rstrip("/") + "/predict"
                resp = requests.post(url, json=payload, timeout=10)
                if resp.status_code != 200:
                    st.error(f"API error {resp.status_code}: {resp.text}")
                else:
                    result = resp.json()
                    st.success("Prediction received")
                    st.write("Prediction (0 = benign, 1 = malignant):", result["prediction"])
                    st.write("Probability of positive (malignant):", round(result["probability"], 4))
            except Exception as e:
                st.error(f"Failed to call API at {api_host}: {e}")
