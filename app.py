import os
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(
    page_title="Oral Cancer Detection System",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "EfficientNet_B0_Oral_Cancer.pth")

if "page" not in st.session_state:
    st.session_state.page = "home"

# ---------------- STYLING ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {font-family: 'Inter', sans-serif;}

.stApp {
    background: #f7fafc;
    color: #142c46;
}

.block-container {
    max-width: 1450px;
    padding: 1rem 2rem 2rem;
}

#MainMenu, footer, header {visibility:hidden;}

[data-testid="stSidebar"] {display:none;}

.brand {
    font-size: 24px;
    font-weight: 800;
    color: #087f91;
}

.brand small {
    display:block;
    font-size:11px;
    color:#708396;
    font-weight:500;
    letter-spacing:1px;
}

.header {
    display:flex;
    align-items:center;
    justify-content:space-between;
    padding:20px 28px;
    background:white;
    border-radius:15px;
    box-shadow:0 3px 18px rgba(20,55,80,.06);
    margin-bottom:20px;
}

.hero {
    background:
    linear-gradient(90deg,rgba(240,248,253,.98) 0%,
    rgba(240,248,253,.92) 43%,rgba(240,248,253,.08) 100%),
    url("https://images.unsplash.com/photo-1606811971618-4486d14f3f99?w=1500");
    background-size:cover;
    background-position:center;
    min-height:440px;
    border-radius:22px;
    padding:75px 55px;
    display:flex;
    align-items:center;
    margin-bottom:35px;
}

.hero-content {max-width:570px;}

.eyebrow {
    color:#078d9b;
    font-size:12px;
    font-weight:800;
    letter-spacing:2px;
}

.hero h1 {
    font-size:clamp(38px,5vw,62px);
    line-height:1.12;
    font-weight:800;
    color:#102b49;
    margin:18px 0;
}

.hero h1 span {color:#078d9b;}

.hero p {
    color:#526b80;
    font-size:17px;
    line-height:1.8;
}

.section-title {
    font-size:30px;
    color:#102b49;
    font-weight:800;
    margin-bottom:8px;
}

.section-subtitle {
    color:#718398;
    font-size:15px;
    margin-bottom:25px;
}

.feature {
    background:white;
    padding:28px;
    border-radius:17px;
    min-height:190px;
    border:1px solid #e6edf3;
    box-shadow:0 5px 20px rgba(20,55,80,.04);
}

.feature-icon {
    font-size:32px;
    margin-bottom:15px;
}

.feature h3 {
    color:#123653;
    font-size:18px;
    font-weight:700;
}

.feature p {
    color:#718398;
    line-height:1.7;
    font-size:14px;
}

.care-section {
    background:linear-gradient(110deg,#e9f5fa,#d5edf3);
    padding:40px;
    border-radius:20px;
    margin-top:35px;
    margin-bottom:30px;
}

.care-section h2 {
    color:#102b49;
    font-size:29px;
    font-weight:800;
}

.care-section p {
    color:#526b80;
    line-height:1.8;
}

.footer {
    background:#092f4c;
    color:white;
    padding:28px;
    text-align:center;
    border-radius:15px;
    margin-top:35px;
    font-size:13px;
}

.panel {
    background:white;
    padding:25px;
    border-radius:18px;
    border:1px solid #e3edf3;
    box-shadow:0 5px 20px rgba(20,55,80,.06);
}

.result {
    padding:25px;
    border-radius:15px;
    text-align:center;
    margin:18px 0;
}

.cancer {
    background:#fff0f0;
    color:#bd202d;
    border:1px solid #ffcaca;
}

.non-cancer {
    background:#e8f8f1;
    color:#087b50;
    border:1px solid #a8e4c8;
}

.result h2 {font-size:29px;font-weight:800;}

.stButton>button {
    background:#07899a;
    color:white;
    border:0;
    border-radius:9px;
    min-height:48px;
    font-weight:700;
    width:100%;
}

.stButton>button:hover {
    background:#07687c;
    color:white;
    border:0;
}

.disclaimer {
    background:#fff8e5;
    padding:15px;
    border-radius:10px;
    color:#70551b;
    font-size:13px;
    margin-top:20px;
}

@media(max-width:768px) {
    .block-container {padding:10px;}
    .hero {padding:35px 22px;min-height:380px;}
    .hero h1 {font-size:38px;}
    .care-section {padding:23px;}
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown("""
<div class="header">
    <div class="brand">
        🦷 Oral Cancer Detection
        <small>ADVANCED ORAL HEALTH SCREENING</small>
    </div>
    <div style="color:#087f91;font-weight:700;">
        YOUR ORAL HEALTH MATTERS
    </div>
</div>
""", unsafe_allow_html=True)


# ================= HOME PAGE =================

if st.session_state.page == "home":

    st.markdown("""
    <div class="hero">
        <div class="hero-content">
            <div class="eyebrow">ORAL HEALTH • DIGITAL SCREENING</div>
            <h1>Innovation in<br>
            <span>Oral Healthcare.</span></h1>
            <p>
            A modern approach to oral image screening.
            Explore an intelligent research-based system
            designed to classify oral images.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Start screening button

    if st.button("Start Screening  →", key="start"):
        st.session_state.page = "screening"
        st.rerun()

    st.markdown("""
    <div style="text-align:center;margin:45px 0 25px;">
        <div class="eyebrow">ORAL HEALTH INNOVATION</div>
        <div class="section-title">Smarter Oral Image Screening</div>
        <div class="section-subtitle">
        Technology designed to support oral health awareness.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Showcase cards

    c1,c2,c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="feature">
            <div class="feature-icon">🦷</div>
            <h3>Oral Image Analysis</h3>
            <p>
            Image-based classification for oral health
            research and screening applications.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="feature">
            <div class="feature-icon">🔬</div>
            <h3>Intelligent Classification</h3>
            <p>
            Deep learning technology designed to
            classify images into two model categories.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="feature">
            <div class="feature-icon">🩺</div>
            <h3>Better Oral Health</h3>
            <p>
            Encouraging professional dental evaluation
            and awareness of oral health.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="care-section">
        <div class="eyebrow">CARE STARTS WITH AWARENESS</div>
        <h2>Your Oral Health Deserves Attention.</h2>
        <p>
        Oral health is an important part of overall health.
        Seek professional dental care for persistent sores,
        unusual patches, lumps or other changes in the mouth.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Explore Oral Image Screening  →", key="bottom_start"):
        st.session_state.page = "screening"
        st.rerun()

    st.markdown("""
    <div class="footer">
        🦷 ORAL CANCER DETECTION SYSTEM
        <br><br>
        Early Detection • Better Care • Healthier Tomorrow
        <br><br>
        Academic Research Prototype
    </div>
    """, unsafe_allow_html=True)


# ================= SCREENING PAGE =================

else:

    if st.button("← Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    st.markdown("""
    <div style="margin:25px 0;">
        <div class="eyebrow">IMAGE SCREENING</div>
        <div class="section-title">Oral Image Analysis</div>
        <div class="section-subtitle">
        Upload an image to view the model classification.
        </div>
    </div>
    """, unsafe_allow_html=True)

    upload_col,result_col = st.columns([0.9,1.2],gap="large")

    with upload_col:
        with st.container(border=True):
            st.markdown("### ☁️ Upload Oral Image")

            uploaded_file = st.file_uploader(
                "Choose an oral image",
                type=["jpg","jpeg","png"]
            )

            if uploaded_file:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image,use_container_width=True)

            predict = st.button(
                "Analyze Image",
                disabled=uploaded_file is None
            )

    with result_col:
        with st.container(border=True):
            st.markdown("### Prediction Result")

            if uploaded_file is None:
                st.info("Your prediction will appear here.")

            elif predict:
                try:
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
                        model.classifier[1].in_features,2
                    )

                    model.load_state_dict(
                        checkpoint["model_state_dict"]
                    )
                    model.to(device)
                    model.eval()

                    transform = transforms.Compose([
                        transforms.Resize((224,224)),
                        transforms.ToTensor(),
                        transforms.Normalize(
                            [0.485,0.456,0.406],
                            [0.229,0.224,0.225]
                        )
                    ])

                    tensor = transform(image).unsqueeze(0).to(device)

                    with torch.no_grad():
                        output = model(tensor)
                        probs = torch.softmax(output,dim=1)[0]

                    cancer = probs[0].item()
                    non_cancer = probs[1].item()

                    index = torch.argmax(probs).item()
                    name = ["Cancer","Non-Cancer"][index]
                    confidence = probs[index].item()*100

                    if name == "Cancer":
                        st.markdown(f"""
                        <div class="result cancer">
                            <h2>⚠️ Cancer</h2>
                            <h3>{confidence:.2f}% Confidence</h3>
                            Model classification
                        </div>
                        """,unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="result non-cancer">
                            <h2>✓ Non-Cancer</h2>
                            <h3>{confidence:.2f}% Confidence</h3>
                            Model classification
                        </div>
                        """,unsafe_allow_html=True)

                    st.markdown("#### Detailed Probabilities")

                    st.write(f"Cancer: {cancer*100:.2f}%")
                    st.progress(cancer)

                    st.write(f"Non-Cancer: {non_cancer*100:.2f}%")
                    st.progress(non_cancer)

                    st.info(
                        "Please consult a qualified dentist or oral "
                        "specialist for clinical evaluation."
                    )

                except Exception as e:
                    st.error(f"Prediction error: {e}")

            else:
                st.info("Click Analyze Image to view the result.")

    st.markdown("""
    <div class="disclaimer">
    <b>Medical Disclaimer:</b>
    This is an academic research prototype, not a medically
    validated diagnostic system. It cannot diagnose or rule out
    oral cancer. Always consult a qualified healthcare professional.
    </div>
    """,unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        ORAL CANCER DETECTION SYSTEM
        <br><br>
        Academic Research Prototype
    </div>
    """,unsafe_allow_html=True)
