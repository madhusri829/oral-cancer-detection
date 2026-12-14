import os
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Oral Cancer Detection System",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "EfficientNet_B0_Oral_Cancer.pth"
)

# ---------------- PROFESSIONAL CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f4faff, #e8f5fc);
    color: #09294b;
}

.block-container {
    max-width: 1450px;
    padding-top: 1rem;
    padding-bottom: 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

/* Navigation */
.navbar {
    background: white;
    padding: 20px 30px;
    border-radius: 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 5px 20px rgba(0,50,90,0.07);
    margin-bottom: 25px;
}

.brand {
    color: #087f91;
    font-size: 23px;
    font-weight: 800;
}

.nav-subtitle {
    color: #52677c;
    font-size: 12px;
}

/* Hero */
.hero {
    background: linear-gradient(110deg, #ffffff, #d9effb, #bde4f2);
    border-radius: 25px;
    padding: 48px 40px;
    margin-bottom: 25px;
    border: 1px solid #d3eaf6;
}

.hero h1 {
    color: #09294b;
    font-size: 43px;
    font-weight: 800;
    line-height: 1.2;
}

.hero h1 span {
    color: #078c9d;
}

.hero p {
    color: #405b73;
    font-size: 17px;
    line-height: 1.7;
}

.hero-tag {
    display: inline-block;
    color: #087f91;
    background: #e0f7f7;
    padding: 8px 16px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
}

.hero-visual {
    text-align: center;
    font-size: 115px;
    padding: 20px;
}

/* Cards */
.card {
    background: white;
    border-radius: 20px;
    padding: 25px;
    border: 1px solid #dcebf5;
    box-shadow: 0 5px 22px rgba(0,50,90,0.07);
    min-height: 250px;
}

.card-heading {
    color: #087f91;
    font-size: 21px;
    font-weight: 800;
    margin-bottom: 18px;
}

.upload-info {
    background: #f2faff;
    border: 2px dashed #8ac5e8;
    border-radius: 15px;
    padding: 20px;
    text-align: center;
    color: #355570;
    margin-bottom: 15px;
}

.result-title {
    color: #09294b;
    font-size: 22px;
    font-weight: 800;
}

.result-box {
    padding: 20px;
    border-radius: 15px;
    margin: 15px 0;
    text-align: center;
}

.cancer {
    background: #fff0f0;
    border: 1px solid #ffcaca;
    color: #bd202d;
}

.non-cancer {
    background: #e8f8f1;
    border: 1px solid #a8e4c8;
    color: #087b50;
}

.result-name {
    font-size: 30px;
    font-weight: 800;
}

.confidence {
    font-size: 24px;
    font-weight: 800;
    margin-top: 8px;
}

.recommendation {
    background: #eaf5ff;
    border: 1px solid #b6dafa;
    padding: 17px;
    border-radius: 13px;
    color: #174b75;
    margin-top: 18px;
}

.disclaimer {
    background: #fff8e5;
    border: 1px solid #f3d58a;
    color: #70551b;
    padding: 15px;
    border-radius: 12px;
    font-size: 13px;
    margin-top: 20px;
}

.footer {
    background: #07385b;
    color: white;
    text-align: center;
    padding: 22px;
    border-radius: 15px;
    margin-top: 30px;
    font-size: 13px;
}

/* Upload button */
div[data-testid="stFileUploader"] {
    background: #f5fbff;
    border-radius: 14px;
}

.stButton > button {
    background: linear-gradient(90deg, #087b9b, #08a6a5);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 13px 25px;
    font-weight: 700;
    width: 100%;
    min-height: 48px;
}

.stButton > button:hover {
    background: #075c7c;
    color: white;
    border: none;
}

div[data-testid="stProgressBar"] > div > div {
    background-color: #07999e;
}

@media (max-width: 768px) {
    .hero h1 {
        font-size: 30px;
    }
    .hero {
        padding: 25px 20px;
    }
    .card {
        padding: 17px;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown("""
<div class="navbar">
    <div>
        <div class="brand">🦷 ORAL CARE</div>
        <div class="nav-subtitle">
            Oral Cancer Detection System
        </div>
    </div>
    <div style="color:#087f91;font-weight:700;">
        HOME &nbsp;&nbsp;&nbsp; ABOUT &nbsp;&nbsp;&nbsp; CONTACT
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------- HERO SECTION ----------------

hero_left, hero_right = st.columns([1.5, 1])

with hero_left:
    st.markdown("""
    <div class="hero">
        <span class="hero-tag">AI-POWERED ORAL SCREENING</span>
        <h1>Detect. <span>Prevent.</span><br>Care.</h1>
        <p>
        Oral Cancer Detection System powered by deep learning.
        Upload an oral image to obtain a Cancer or Non-Cancer
        classification using the EfficientNet-B0 model.
        </p>
        <b style="color:#087f91;">
        Early Detection • Better Care • Healthier Tomorrow
        </b>
    </div>
    """, unsafe_allow_html=True)

with hero_right:
    st.markdown("""
    <div class="hero hero-visual">
        🦷
        <div style="font-size:17px;color:#087f91;font-weight:700;">
        Intelligent Oral Image Screening
        </div>
        <div style="font-size:13px;color:#52677c;">
        Deep Learning Technology
        </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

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


# ---------------- IMAGE TRANSFORMATION ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------- UPLOAD AND PREDICTION ----------------

upload_col, result_col = st.columns([0.85, 1.4], gap="large")

with upload_col:

    st.markdown("""
    <div class="card">
        <div class="card-heading">☁️ Upload Oral Image</div>
        <div class="upload-info">
            <h2>📷</h2>
            <b>Upload your oral image</b>
            <p>Choose an image from your device</p>
            <small>Supported formats: JPG, JPEG, PNG</small>
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Select Oral Image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Oral Image",
            use_container_width=True
        )

        predict_button = st.button(
            "🔍  ANALYZE IMAGE",
            use_container_width=True
        )
    else:
        predict_button = False
        st.info("Please upload an oral image to begin.")

with result_col:

    st.markdown("""
    <div class="card">
        <div class="card-heading">📊 Prediction Result</div>
    </div>
    """, unsafe_allow_html=True)

    if uploaded_file and predict_button:

        try:
            model, device = load_model()

            input_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]

            cancer_probability = probabilities[0].item()
            non_cancer_probability = probabilities[1].item()

            predicted_index = torch.argmax(probabilities).item()

            class_names = ["Cancer", "Non-Cancer"]
            predicted_class = class_names[predicted_index]

            confidence = probabilities[predicted_index].item() * 100

            if predicted_class == "Cancer":
                st.markdown(f"""
                <div class="result-box cancer">
                    <div class="result-name">⚠️ Cancer</div>
                    <div class="confidence">
                    Confidence: {confidence:.2f}%
                    </div>
                    <p>Model classified this image as Cancer.</p>
                </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown(f"""
                <div class="result-box non-cancer">
                    <div class="result-name">✓ Non-Cancer</div>
                    <div class="confidence">
                    Confidence: {confidence:.2f}%
                    </div>
                    <p>Model classified this image as Non-Cancer.</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### Detailed Prediction Probabilities")

            st.write(f"Cancer: {cancer_probability * 100:.2f}%")
            st.progress(cancer_probability)

            st.write(f"Non-Cancer: {non_cancer_probability * 100:.2f}%")
            st.progress(non_cancer_probability)

            st.markdown("""
            <div class="recommendation">
                <b>🩺 Recommendation</b><br>
                Please consult a qualified dentist or oral
                healthcare professional for clinical evaluation.
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

    else:
        st.info(
            "Upload an oral image and click ANALYZE IMAGE "
            "to view the prediction results."
        )


# ---------------- DISCLAIMER ----------------

st.markdown("""
<div class="disclaimer">
    <b>⚠️ Medical Disclaimer</b><br>
    This application is an academic research prototype.
    It is not a medically validated diagnostic system and
    must not be used to diagnose or rule out oral cancer.
    Always seek advice from a qualified healthcare professional.
</div>
""", unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    🦷 Oral Cancer Detection System
    <br><br>
    Powered by EfficientNet-B0 Deep Learning Model
    <br><br>
    Academic Research Project | Early Detection • Better Care
</div>
""", unsafe_allow_html=True)
