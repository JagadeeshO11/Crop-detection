import streamlit as st
import numpy as np
import joblib
import requests
from PIL import Image
import time

# ---------------- CONFIG ----------------
MODEL_PATH = "vegetation_model.pkl"   # trained model
IMG_SIZE = (128, 128)

# Prefer Streamlit secrets in deployment. The environment fallback keeps local runs easy.
THINGSPEAK_API_KEY = st.secrets.get("THINGSPEAK_API_KEY", "")
THINGSPEAK_URL = "https://api.thingspeak.com/update"
SEND_INTERVAL = 15  # seconds (ThingSpeak limit)
# ---------------------------------------

st.set_page_config(
    page_title="Crop Detection",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    model_loaded = True
except Exception as exc:
    model = None
    model_loaded = False
    st.error(f"Unable to load the model: {exc}")

# =========================
# FEATURE EXTRACTION (SAME AS TRAINING)
# =========================
def extract_features(image):
    image = image.resize(IMG_SIZE)
    img = np.array(image)

    r = img[:, :, 0].mean()
    g = img[:, :, 1].mean()
    b = img[:, :, 2].mean()

    green_ratio = g / (r + b + 1e-6)
    return np.array([[r, g, b, green_ratio]])

# =========================
# SEND TO THINGSPEAK
# =========================
def send_to_thingspeak(value):
    if not THINGSPEAK_API_KEY:
        return None

    payload = {
        "api_key": THINGSPEAK_API_KEY,
        "field2": value
    }
    response = requests.get(THINGSPEAK_URL, params=payload, timeout=5)
    return response.status_code

# =========================
# STREAMLIT UI - COMPACT DASHBOARD
# =========================

if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'last_prediction' not in st.session_state:
    st.session_state.last_prediction = None


def get_prediction_counts(history):
    counts = {"CROP": 0, "NON-CROP": 0}

    for prediction in history:
        label = str(prediction.get("label", "")).strip().upper().replace("_", "-")
        if label in counts:
            counts[label] += 1

    return counts

# Minimal CSS
st.markdown("""
    <style>
    .header {
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #2ecc71, #27ae60);
        color: white;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .metric-box {
        background: white;
        padding: 1rem;
        border-radius: 6px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .upload-zone {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 1.5rem;
        border-radius: 8px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("<div class='header'><h2>🌿 Crop Detection Dashboard</h2></div>", unsafe_allow_html=True)

if model_loaded:
    st.success("✅ Model loaded successfully")

# Main Layout
col_left, col_right = st.columns([1, 1])

# LEFT PANEL - UPLOAD & PREDICT
with col_left:
    st.markdown("<div class='upload-zone'><b>📸 Upload Image</b></div>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    # Settings
    st.write("**⚙️ Quick Settings:**")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        auto_send = st.toggle("Auto IoT Send", value=bool(THINGSPEAK_API_KEY))
    with col_s2:
        show_details = st.toggle("Show Details", value=False)

# RIGHT PANEL - STATS
with col_right:
    st.write("**📊 Quick Stats:**")
    stat_col1, stat_col2, stat_col3 = st.columns(3)
    counts = get_prediction_counts(st.session_state.prediction_history)

    with stat_col1:
        st.metric("Total", len(st.session_state.prediction_history))

    with stat_col2:
        st.metric("🌾 Crop", counts["CROP"])

    with stat_col3:
        st.metric("🏢 Non-Crop", counts["NON-CROP"])

st.divider()

# IMAGE & PREDICTION
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    col_img, col_pred, col_result = st.columns([1, 0.8, 1.2])

    # Image
    with col_img:
        st.image(image, caption="Your Image", width='stretch')

    # Predict Button
    with col_pred:
        st.write("")
        st.write("")
        if st.button("🚀 PREDICT", use_container_width=True, type="primary"):
            if not model_loaded:
                st.error("Model is not available. Please check the deployment files.")
            else:
                with st.spinner("🔄 Processing..."):
                    features = extract_features(image)
                    pred = model.predict(features)[0]
                    prob = model.predict_proba(features)[0]

                # Determine result
                if pred == 1:
                    label = "CROP"
                    confidence = prob[1]
                else:
                    label = "NON-CROP"
                    confidence = prob[0]

                # Save to history
                st.session_state.prediction_history.append({
                    'label': label,
                    'confidence': confidence,
                    'timestamp': time.strftime("%H:%M:%S")
                })

                st.session_state.last_prediction = {
                    'label': label,
                    'confidence': confidence,
                    'prob': prob,
                    'sent_to_thingspeak': False
                }
                st.rerun()

    # Results
    with col_result:
        if st.session_state.last_prediction:
            pred_data = st.session_state.last_prediction

            st.markdown(f"""
            <div style="background: white; padding: 1.5rem; border-radius: 8px; box-shadow: 0 2px 6px rgba(0,0,0,0.1);">
                <h3 style="color: #2ecc71;">✅ {pred_data['label']}</h3>
                <p style="font-size: 1.5em; font-weight: bold; color: #2c3e50;">
                    {pred_data['confidence']*100:.1f}%
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Confidence bar
            st.progress(float(pred_data['confidence']))

            # Detailed scores
            if show_details:
                st.write("**Scores:**")
                st.write(f"- Crop: {pred_data['prob'][1]*100:.1f}%")
                st.write(f"- Non-Crop: {pred_data['prob'][0]*100:.1f}%")

            # IoT Send
            if auto_send and not pred_data.get('sent_to_thingspeak', False):
                if THINGSPEAK_API_KEY:
                    value_to_send = 1 if pred_data['label'] == 'CROP' else 0
                    try:
                        status = send_to_thingspeak(value_to_send)
                        if status == 200:
                            st.session_state.last_prediction['sent_to_thingspeak'] = True
                            st.toast("✅ Sent to ThingSpeak!", icon="✅")
                        else:
                            st.toast("⚠️ IoT Error", icon="⚠️")
                    except requests.RequestException:
                        st.toast("⚠️ Could not reach ThingSpeak", icon="⚠️")
                else:
                    st.info("ThingSpeak is disabled because no `THINGSPEAK_API_KEY` secret is configured.")

st.divider()

# History
st.write("**📜 History:**")
if st.session_state.prediction_history:
    history_col1, history_col2, history_col3 = st.columns(3)

    with history_col1:
        st.write("**Time**")
        for p in st.session_state.prediction_history[-5:]:
            st.write(p['timestamp'])

    with history_col2:
        st.write("**Type**")
        for p in st.session_state.prediction_history[-5:]:
            emoji = "🌾" if p['label'] == 'CROP' else "🏢"
            st.write(f"{emoji} {p['label']}")

    with history_col3:
        st.write("**Confidence**")
        for p in st.session_state.prediction_history[-5:]:
            st.write(f"{p['confidence']*100:.1f}%")
else:
    st.info("No predictions yet")
