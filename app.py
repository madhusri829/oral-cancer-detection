
import os
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Oral Cancer Detection",
    page_icon="🦷",
    layout="centered"
)

# PROJECT DIRECTORY
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# MODEL FILE IN GITHUB REPOSITORY
MODEL_PATH = os.path.join(
    BASE_DIR,
    "EfficientNet_B0_Oral_Cancer.pth"
)

# LOAD CNN MODEL
@st.cache_resource
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            f"Available files: {os.listdir(BASE_DIR)}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        2
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model, device


# IMAGE PREPROCESSING
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# FRONTEND
st.title("🦷 Oral Cancer Detection System")

st.write(
    "Upload an oral image for AI-based classification."
)

st.info(
    "Research prototype for oral image classification."
)

uploaded_file = st.file_uploader(
    "Upload Oral Image",
    type=["jpg", "jpeg", "png"]
)

# IMAGE DISPLAY
if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Oral Image",
            use_container_width=True
        )

        # PREDICTION BUTTON
        if st.button("Predict", type="primary"):

            try:
                with st.spinner("Analyzing image..."):

                    model, device = load_model()

                    image_tensor = transform(
                        image
                    ).unsqueeze(0).to(device)

                    with torch.no_grad():

                        outputs = model(image_tensor)

                        probabilities = torch.softmax(
                            outputs,
                            dim=1
                        )[0]

                    classes = ["Cancer", "Non-Cancer"]

                    predicted_index = probabilities.argmax().item()

                    prediction = classes[predicted_index]

                    confidence = (
                        probabilities[predicted_index].item()
                        * 100
                    )

                # DISPLAY RESULT
                st.subheader("Prediction Result")

                st.write("Predicted Category:", prediction)

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.write("Class probabilities:")

                st.write(
                    f"Cancer: {probabilities[0].item() * 100:.2f}%"
                )

                st.write(
                    f"Non-Cancer: {probabilities[1].item() * 100:.2f}%"
                )

                if prediction == "Cancer":
                    st.error(
                        "Cancer class predicted. "
                        "Please seek clinical evaluation."
                    )
                else:
                    st.success(
                        "Non-Cancer class predicted. "
                        "This does not rule out disease."
                    )

                st.warning(
                    "This is a research prototype, not a medically "
                    "validated diagnostic tool. Model confidence is "
                    "not diagnostic certainty. Consult a qualified "
                    "healthcare professional."
                )

            except Exception as e:
                st.error(f"Prediction error: {str(e)}")

    except Exception as e:
        st.error(f"Image processing error: {str(e)}")

# FOOTER
st.divider()

st.caption(
    "CNN Architecture: EfficientNet-B0 | "
    "Framework: PyTorch | Frontend: Streamlit"
)

st.caption("Developed for academic research purposes.")
