import os
import base64
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Oral Cancer Detection",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "EfficientNet_B0_Oral_Cancer.pth")
BG_PATH = os.path.join(BASE_DIR, "medical_background.jpg")

# ---------------- LOAD BACKGROUND ----------------

def get_background():
    if os.path.exists(BG_PATH):
        with open(BG_PATH, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        return f"data:image/jpeg;base64,{encoded}"
    return ""

background = get_background()

# ---------------- CSS DESIGN ----------------

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background: linear-gradient(135deg, #edf7fc, #dceef8);
    color: #09294b;
}}

.block-container {{
    max-width: 1500px;
    padding: 1rem 2rem 2rem 2rem;
}}

#MainMenu, footer, header {{
    visibility: hidden;
}}

[data-testid="stSidebar"] {{
    display: none;
}}

/* Header */

.header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(255,255,255,0.94);
    padding: 18px 30px;
    border-radius: 18px;
    box-shadow: 0 4px 18px rgba(0,45,80,0.07);
    margin-bottom: 22px;
}}

.logo {{
    color: #078c9c;
    font-size: 25px;
    font-weight: 800;
}}

.logo-sub {{
    color: #64788a;
    font-size: 12px;
}}

.header-right {{
    color: #087f91;
    font-weight: 700;
    font-size: 14px;
}}

/* Hero */

.hero {{
    background-image:
        linear-gradient(90deg,
        rgba(239,248,255,0.97) 0%,
        rgba(225,243,252,0.88) 48%,
        rgba(220,240,250,0.30) 100%),
        url("{background}");
    background-size: cover;
    background-position: center;
    background-color: #dceef8;
    min-height: 340px;
    border-radius: 25px;
    padding: 55px 45px;
    margin-bottom: 25px;
    border: 1px solid #d7eaf5;
}}

.hero h1 {{
    color: #09294b;
    font-size: clamp(34px, 4vw, 53px);
    font-weight: 800;
    line-height: 1.15;
    margin-bottom: 12px;
}}

.hero h1 span {{
    color: #078d9e;
}}

.hero p {{
    color: #3d5b74;
    font-size: 17px;
    line-height: 1.7;
    max-width: 570px;
}}

.hero-tag {{
    display: inline-block;
    background: #d9f4f2;
    color: #087f91;
    border-radius: 25px;
    padding: 8px 15px;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 18px;
}}

/* Main cards */

.panel {{
    background: rgba(255,255,255,0.97);
    border: 1px solid #dcebf5;
    border-radius: 20px;
    padding: 25px;
    box-shadow: 0 6px 22px rgba(0,45,80,0.08);
    min-height: 480px;
}}

.panel-title {{
    color: #087f91;
    font-size: 22px;
    font-weight: 800;
    margin-bottom: 20px;
}}

.upload-area {{
    background: #f4faff;
    border: 2px dashed #83bce1;
    border-radius: 16px;
    padding: 30px 15px;
    text-align: center;
    color: #355570;
    margin-bottom: 15px;
}}

.upload-icon {{
    font-size: 48px;
    margin-bottom: 8px;
}}

.result-card {{
    border-radius: 16px;
    padding: 22px;
    text-align: center;
    margin: 15px 0;
}}

.cancer {{
    background: #fff0f0;
    border: 1px solid #ffcaca;
    color: #bd202d;
}}

.non-cancer {{
    background: #e8f8f1;
    border: 1px solid #a8e4c8;
    color: #087b50;
}}

.result-name {{
    font-size: 30px;
    font-weight: 800;
}}

.confidence {{
    font-size: 23px;
    font-weight: 700;
    margin-top: 8px;
}}

.recommendation {{
    background: #eaf5ff;
    border: 1px solid #b6dafa;
    border-radius: 13px;
    padding: 18px;
    color: #174b75;
    margin-top: 18px;
    line-height: 1.6;
}}

.disclaimer {{
    background: #fff8e5;
    border: 1px solid #f1d58a;
    color: #70551b;
    border-radius: 12px;
    padding: 15px;
    font-size: 12px;
    margin-top: 22px;
    line-height: 1.6;
}}

/* Buttons */

.stButton > button {{
    background: linear-gradient(90deg,#087b9b,#08a6a5);
    color: white;
    border: none;
    border-radius: 12px;
    font-size: 16px;
    font-weight: 700;
    min-height: 50px;
    width: 100%;
}}

.stButton > button:hover {{
    background: #075c7c;
    color: white;
    border: none;
}}

[data-testid="stFileUploader"] {{
    background: #f5fbff;
    border-radius: 12px;
    padding: 8px;
}}

.footer {{
    text-align: center;
    color: #527087;
    padding: 18px;
    font-size: 12px;
}}

@media(max-width: 768px) {{
    .block-container {{
        padding: 0.7rem;
    }}
    .header {{
        padding: 15px;
    }}
    .hero {{
        padding: 28px 20px;
        min-height: 280px;
    }}
    .panel {{
        padding: 17px;
        min-height: auto;
    }}
}}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown("""
<div class="header">
    <div>
        <div class="logo">🦷 Oral Cancer Detection</div>
        <div class="logo-sub">AI-Powered Oral Image Screening</div>
    </div>
    <div class="header-right">YOUR ORAL HEALTH MATTERS</div>
</div>
""", unsafe_allow_html=True)

# ---------------- HERO ----------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">AI-POWERED ORAL SCREENING</div>
    <h1>Detect. <span>Prevent.</span><br>Care.</h1>
    <p>
        Early Detection. Better Care. Healthier Tomorrow.<br>
        Upload an oral image to receive a Cancer or Non-Cancer
        classification from our image analysis model.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features, 2
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, device


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------- UPLOAD AND RESULTS ----------------

upload_col, result_col = st.columns([0.85, 1.4], gap="large")

with upload_col:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">☁️ Upload Oral Image</div>
        <div class="upload-area">
            <div class="upload-icon">📷</div>
            <b>Upload your oral image</b>
            <p>Choose an image from your device</p>
            <small>JPG, JPEG, PNG</small>
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    predict_button = st.button(
        "🔍  ANALYZE IMAGE",
        use_container_width=True,
        disabled=uploaded_file is None
    )

with result_col:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">▥ Prediction Result</div>
    """, unsafe_allow_html=True)

    if uploaded_file is None:
        st.info("Your prediction result will appear here after image analysis.")

    elif predict_button:

        try:
            with st.spinner("Analyzing uploaded image..."):

                model, device = load_model()

                input_tensor = transform(image).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = model(input_tensor)
                    probabilities = torch.softmax(outputs, dim=1)[0]

                cancer_prob = probabilities[0].item()
                non_cancer_prob = probabilities[1].item()

                predicted_index = torch.argmax(probabilities).item()
                class_names = ["Cancer", "Non-Cancer"]

                predicted_class = class_names[predicted_index]
                confidence = probabilities[predicted_index].item() * 100

            if predicted_class == "Cancer":
                st.markdown(f"""
                <div class="result-card cancer">
                    <div class="result-name">⚠️ Cancer</div>
                    <div class="confidence">{confidence:.2f}%</div>
                    <p>Model classification: Cancer</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card non-cancer">
                    <div class="result-name">✓ Non-Cancer</div>
                    <div class="confidence">{confidence:.2f}%</div>
                    <p>Model classification: Non-Cancer</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### Detailed Prediction")

            st.write(f"Cancer — {cancer_prob * 100:.2f}%")
            st.progress(cancer_prob)

            st.write(f"Non-Cancer — {non_cancer_prob * 100:.2f}%")
            st.progress(non_cancer_prob)

            st.markdown("""
            <div class="recommendation">
                <b>🩺 Recommendation</b><br>
                Please consult a qualified dentist or oral specialist
                for clinical examination and professional advice.
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Unable to complete prediction: {e}")

    else:
        st.info("Click Analyze Image to view the prediction.")

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- DISCLAIMER ----------------

st.markdown("""
<div class="disclaimer">
<b>Medical Disclaimer:</b>
This application is an academic research prototype, not a
medically validated diagnostic system. It cannot diagnose or
rule out oral cancer. Always consult a qualified healthcare
professional for medical evaluation.
</div>

<div class="footer">
    🦷 Oral Cancer Detection System
    <br>
    Early Detection • Better Care • Healthier Tomorrow
</div>
""", unsafe_allow_html=True)
