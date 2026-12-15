
import os
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="OralCare | Oral Screening",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Existing Cancer / Non-Cancer model
MODEL_PATH = os.path.join(
    BASE_DIR, "EfficientNet_B0_Oral_Cancer.pth"
)

# New Intraoral Disease model
INTRAORAL_MODEL_PATH = os.path.join(
    BASE_DIR, "EfficientNet_B0_Intraoral_Disease.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INTRAORAL_CLASSES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Hypodontia",
    "Mouth Ulcer",
    "Tooth Discoloration"
]

# ---------------- DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f7f9f8;
    color: #172b35;
}

header, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 1.5rem;
    max-width: 1250px;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 25px;
    font-weight: 800;
    color: #123c45;
}

.brand span {
    color: #269b87;
}

.hero {
    background:
      linear-gradient(90deg,
      rgba(8,40,47,.90),
      rgba(8,40,47,.48)),
      url('https://images.unsplash.com/photo-1606811971618-4486d14f3f99?w=1600');
    background-size: cover;
    background-position: center;
    border-radius: 22px;
    min-height: 390px;
    padding: 65px 55px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    color: white;
    margin-top: 25px;
}

.hero h1 {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(35px, 5vw, 58px);
    line-height: 1.12;
    max-width: 650px;
    color: white;
}

.hero p {
    font-size: 17px;
    max-width: 520px;
    line-height: 1.7;
    color: #e1eeee;
}

.section-title {
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    color: #153b43;
}

.upload-panel {
    background: white;
    border: 1px solid #e2eae7;
    padding: 25px;
    border-radius: 18px;
}

.result-panel {
    background: white;
    border: 1px solid #e2eae7;
    border-radius: 18px;
    padding: 28px;
}

.disease-name {
    font-family: 'Manrope', sans-serif;
    font-size: 32px;
    font-weight: 800;
    color: #167c6b;
}

.small-muted {
    color: #71838a;
    font-size: 14px;
}

div.stButton > button {
    background: #147d70;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 13px 25px;
    font-weight: 700;
    width: 100%;
    min-height: 48px;
}

div.stButton > button:hover {
    background: #105e55;
    color: white;
}

[data-testid="stFileUploader"] {
    background: #f8fbfa;
    border: 1px dashed #9bbdb4;
    border-radius: 12px;
    padding: 15px;
}

hr {
    border-color: #e5ece9;
}

@media(max-width: 700px) {
    .hero {
        padding: 35px 24px;
        min-height: 340px;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------------- IMAGE PROCESSING ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(image, model, class_names):

    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    confidence, predicted_index = torch.max(probabilities, dim=0)

    return (
        class_names[predicted_index.item()],
        confidence.item() * 100,
        probabilities.cpu().tolist()
    )


# ---------------- EXISTING CANCER MODEL LOADING ----------------

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None, None, "Model file not found."

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            class_mapping = checkpoint.get("class_mapping")
        else:
            state_dict = checkpoint
            class_mapping = None

        if class_mapping:
            class_names = [
                name for name, index in
                sorted(class_mapping.items(), key=lambda x: x[1])
            ]
            num_classes = len(class_names)

        else:
            weight = state_dict.get("classifier.1.weight")

            if weight is None:
                raise ValueError(
                    "Cannot identify model output classes."
                )

            num_classes = weight.shape[0]

            class_names = (
                ["Cancer", "Non-Cancer"]
                if num_classes == 2
                else [f"Class {i}" for i in range(num_classes)]
            )

        model = models.efficientnet_b0(weights=None)

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes
        )

        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()

        return model, class_names, None

    except Exception as e:
        return None, None, str(e)


# ---------------- NEW INTRAORAL MODEL LOADING ----------------

@st.cache_resource
def load_intraoral_model():

    if not os.path.exists(INTRAORAL_MODEL_PATH):
        return None, None, "Intraoral model file not found."

    try:
        checkpoint = torch.load(
            INTRAORAL_MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            class_mapping = checkpoint.get("class_mapping")
        else:
            state_dict = checkpoint
            class_mapping = None

        if class_mapping:
            class_names = [
                name for name, index in
                sorted(class_mapping.items(), key=lambda x: x[1])
            ]
        else:
            class_names = INTRAORAL_CLASSES

        if class_names != INTRAORAL_CLASSES:
            raise ValueError(
                "Intraoral checkpoint class order does not match "
                "the configured six classes."
            )

        model = models.efficientnet_b0(weights=None)

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            6
        )

        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()

        return model, class_names, None

    except Exception as e:
        return None, None, str(e)


# ---------------- HEADER ----------------

header1, header2 = st.columns([3, 1])

with header1:
    st.markdown(
        '<div class="brand">Oral<span>Care.</span></div>',
        unsafe_allow_html=True
    )

with header2:
    st.markdown(
        '<p style="text-align:right;color:#55716e;">'
        'ORAL SCREENING PLATFORM</p>',
        unsafe_allow_html=True
    )


# ---------------- SESSION STATE ----------------

if "page" not in st.session_state:
    st.session_state.page = "home"

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "intraoral_prediction" not in st.session_state:
    st.session_state.intraoral_prediction = None


# ---------------- LANDING PAGE ----------------

if st.session_state.page == "home":

    st.markdown("""
    <div class="hero">
        <h1>Better awareness.<br>Healthier smiles.</h1>
        <p>
        An image-based oral screening research platform
        designed to help review oral images and display
        model-generated classification results.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    left, right = st.columns([1, 3])

    with left:
        if st.button("START ORAL SCREENING →"):
            st.session_state.page = "screening"
            st.rerun()


# ---------------- CANCER / NON-CANCER SCREENING ----------------

elif st.session_state.page == "screening":

    if st.button("← Back to Home"):
        st.session_state.page = "home"
        st.session_state.prediction = None
        st.rerun()

    st.write("")

    st.markdown(
        '<div class="section-title">Oral Image Screening</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="small-muted">Upload a clear oral image to view '
        'the classification result.</p>',
        unsafe_allow_html=True
    )

    model, class_names, model_error = load_model()

    if model_error:
        st.error("Model could not be loaded: " + model_error)

    left, right = st.columns([1, 1], gap="large")

    with left:

        st.markdown(
            '<div class="upload-panel">',
            unsafe_allow_html=True
        )

        st.subheader("Upload Image")

        uploaded_file = st.file_uploader(
            "Choose an oral image",
            type=["jpg", "jpeg", "png"],
            key="cancer_upload"
        )

        image = None

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded oral image",
                use_container_width=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

        predict_button = st.button(
            "PREDICT RESULT",
            disabled=(uploaded_file is None or model is None),
            key="cancer_predict"
        )

    with right:

        st.markdown(
            '<div class="result-panel">',
            unsafe_allow_html=True
        )

        st.subheader("Screening Result")

        if predict_button and image is not None and model is not None:

            try:
                predicted_class, confidence, probabilities = (
                    predict_image(image, model, class_names)
                )

                if predicted_class not in ["Cancer", "Non-Cancer"]:
                    raise ValueError(
                        "The existing model must have Cancer and "
                        "Non-Cancer as its two classes."
                    )

                st.session_state.prediction = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "classes": class_names
                }

                st.session_state.intraoral_prediction = None

            except Exception as e:
                st.error("Prediction failed: " + str(e))

        if st.session_state.prediction is not None:

            result = st.session_state.prediction

            st.markdown(
                f'<div class="disease-name">{result["class"]}</div>',
                unsafe_allow_html=True
            )

            st.caption("Predicted dataset category / class")

            # ---------------- REFERRAL DECISION ----------------

            st.subheader("Referral Decision")

            if result["class"] == "Cancer":

                st.error("Referral")

                st.write(
                    "Cancer category predicted. Consultation with "
                    "a qualified dental or medical professional "
                    "is recommended."
                )

            else:

                st.success("Non-Referral (Cancer-based model flag)")

                st.write(
                    "The model did not predict the Cancer category. "
                    "This does not establish that the mouth is healthy "
                    "or that dental care is unnecessary."
                )

                st.divider()

                st.subheader("Additional Oral Disease Screening")

                st.write(
                    "Continue with the separate six-class "
                    "Intraoral Disease Classification model."
                )

                if st.button("OPEN INTRAORAL DISEASE MENU →"):
                    st.session_state.page = "intraoral"
                    st.session_state.intraoral_prediction = None
                    st.rerun()

            # ---------------- MODEL CONFIDENCE ----------------

            st.metric(
                "Model confidence",
                f'{result["confidence"]:.2f}%'
            )

            st.divider()

            st.subheader("Class Probability Breakdown")

            for name, probability in zip(
                result["classes"],
                result["probabilities"]
            ):
                st.write(
                    f"**{name}** — {probability * 100:.2f}%"
                )
                st.progress(float(probability))

        else:

            st.markdown(
                '<p class="small-muted">Your prediction will appear '
                'here after uploading an image and selecting Predict.</p>',
                unsafe_allow_html=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")

    st.caption(
        "Research prototype only. Results must not be used to diagnose, "
        "exclude, or treat oral disease. Consult a qualified dental "
        "professional for clinical evaluation."
    )


# ---------------- INTRAORAL DISEASE MENU ----------------

elif st.session_state.page == "intraoral":

    if st.button("← Back to Cancer Screening"):
        st.session_state.page = "screening"
        st.session_state.intraoral_prediction = None
        st.rerun()

    st.write("")

    st.markdown(
        '<div class="section-title">'
        'Intraoral Disease Classification'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="small-muted">Upload an oral image to classify '
        'it into one of six intraoral disease categories.</p>',
        unsafe_allow_html=True
    )

    intraoral_model, intraoral_names, intraoral_error = (
        load_intraoral_model()
    )

    if intraoral_error:
        st.error(
            "Intraoral model could not be loaded: "
            + intraoral_error
        )

    left, right = st.columns([1, 1], gap="large")

    with left:

        st.markdown(
            '<div class="upload-panel">',
            unsafe_allow_html=True
        )

        st.subheader("Upload Image")

        intraoral_file = st.file_uploader(
            "Choose an intraoral image",
            type=["jpg", "jpeg", "png"],
            key="intraoral_upload"
        )

        intraoral_image = None

        if intraoral_file:
            intraoral_image = Image.open(
                intraoral_file
            ).convert("RGB")

            st.image(
                intraoral_image,
                caption="Uploaded intraoral image",
                use_container_width=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

        intraoral_button = st.button(
            "PREDICT INTRAORAL DISEASE",
            disabled=(
                intraoral_file is None
                or intraoral_model is None
            ),
            key="intraoral_predict"
        )

    with right:

        st.markdown(
            '<div class="result-panel">',
            unsafe_allow_html=True
        )

        st.subheader("Intraoral Screening Result")

        if (
            intraoral_button
            and intraoral_image is not None
            and intraoral_model is not None
        ):

            try:
                predicted_class, confidence, probabilities = (
                    predict_image(
                        intraoral_image,
                        intraoral_model,
                        intraoral_names
                    )
                )

                st.session_state.intraoral_prediction = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "classes": intraoral_names
                }

            except Exception as e:
                st.error(
                    "Intraoral prediction failed: " + str(e)
                )

        if st.session_state.intraoral_prediction is not None:

            result = st.session_state.intraoral_prediction

            st.markdown(
                f'<div class="disease-name">{result["class"]}</div>',
                unsafe_allow_html=True
            )

            st.caption("Predicted intraoral disease category")

            st.metric(
                "Model confidence",
                f'{result["confidence"]:.2f}%'
            )

            st.divider()

            st.subheader("Class Probability Breakdown")

            for name, probability in zip(
                result["classes"],
                result["probabilities"]
            ):
                st.write(
                    f"**{name}** — {probability * 100:.2f}%"
                )
                st.progress(float(probability))

            st.divider()

            st.subheader("Referral Decision")

            st.info(
                "Referral assessment is not yet available for this "
                "six-class model. Its disease prediction alone cannot "
                "determine whether referral is necessary."
            )

        else:

            st.markdown(
                '<p class="small-muted">Your prediction will appear '
                'here after uploading an image and selecting Predict.</p>',
                unsafe_allow_html=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")

    st.caption(
        "Research prototype only. This result is not a medical diagnosis. "
        "Consult a qualified dental professional for clinical evaluation."
    )
