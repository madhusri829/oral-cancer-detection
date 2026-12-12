import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(
    page_title="Oral Cancer Detection",
    page_icon="🦷",
    layout="centered"
)

MODEL_PATH = "/content/drive/MyDrive/Oral Screening image model/EfficientNet_B0_Oral_Cancer.pth"

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

st.title("🦷 Oral Cancer Detection System")
st.write("Upload an oral image for AI-based classification.")

uploaded_file = st.file_uploader(
    "Upload Oral Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Oral Image", use_container_width=True)

    if st.button("Predict", type="primary"):
        with st.spinner("Analyzing image..."):
            model, device = load_model()

            image_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]

            classes = ["Cancer", "Non-Cancer"]
            predicted_index = probabilities.argmax().item()

            prediction = classes[predicted_index]
            confidence = probabilities[predicted_index].item() * 100

        st.subheader("Prediction Result")
        st.write("Predicted Category:", prediction)
        st.write(f"Confidence: {confidence:.2f}%")

        if prediction == "Cancer":
            st.error("Cancer class predicted. Please seek clinical evaluation.")
        else:
            st.success("Non-Cancer class predicted. This does not rule out disease.")

        st.warning(
            "Research prototype only. This prediction is not a medical "
            "diagnosis. Consult a qualified healthcare professional."
        )
