
import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image


# -------------------- PAGE SETTINGS --------------------

st.set_page_config(
    page_title="OralCare | Gum Health Screening",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "ResNet50_Gum_Disease_Final.pth"
CLASS_PATH = BASE_DIR / "class_names.json"

DEFAULT_CLASSES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Hypodontia",
    "Mouth_Ulcer",
    "Tooth_Discoloration"
]


# -------------------- CUSTOM DESIGN --------------------

st.markdown("""
<style>
    .stApp {
        background-color: #f7faf8;
    }

    .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }

    h1, h2, h3 {
        color: #174d3b;
    }

    .main-header {
        background: #ffffff;
        padding: 25px 30px;
        border-radius: 14px;
        border: 1px solid #e0ebe4;
        margin-bottom: 20px;
    }

    .brand {
        color: #176b4b;
        font-size: 30px;
        font-weight: 700;
    }

    .tagline {
        color: #60756a;
        font-size: 15px;
        margin-top: 5px;
    }

    .section-card {
        background: #ffffff;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #e0ebe4;
        min-height: 250px;
    }

    .section-title {
        color: #174d3b;
        font-size: 21px;
        font-weight: 700;
        margin-bottom: 15px;
    }

    .stButton > button {
        background-color: #19764f;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        min-height: 45px;
    }

    .stButton > button:hover {
        background-color: #125b3c;
        color: white;
    }

    .footer {
        text-align: center;
        color: #718278;
        padding: 25px 5px;
        font-size: 13px;
    }

    .note {
        background: #edf6f0;
        padding: 15px;
        border-radius: 10px;
        color: #315d47;
        border-left: 4px solid #19764f;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)


# -------------------- LOAD CLASS NAMES --------------------

def load_classes():
    if not CLASS_PATH.exists():
        return DEFAULT_CLASSES

    with open(CLASS_PATH, "r") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        try:
            return [
                name for name, index in
                sorted(data.items(), key=lambda item: int(item[1]))
            ]
        except (ValueError, TypeError):
            return list(data.keys())

    return DEFAULT_CLASSES


CLASS_NAMES = load_classes()


# -------------------- LOAD MODEL --------------------

@st.cache_resource
def load_screening_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}"
        )

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint and isinstance(
            checkpoint["model"], dict
        ):
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint.state_dict()

    # Remove DataParallel prefixes if present
    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict)
    model.eval()

    return model


# -------------------- IMAGE PREPROCESSING --------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -------------------- HEADER --------------------

st.markdown("""
<div class="main-header">
    <div class="brand">OralCare</div>
    <div class="tagline">Gum Health Screening</div>
    <div class="tagline">
        A digital platform for reviewing oral images
        and supporting oral health awareness.
    </div>
</div>
""", unsafe_allow_html=True)


# -------------------- MAIN CONTENT --------------------

left_col, right_col = st.columns(2, gap="large")

with left_col:

    st.markdown(
        '<div class="section-title">Upload Oral Image</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an oral image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Oral Image",
            use_container_width=True
        )

    else:
        image = None
        st.info("Upload an oral image to begin screening.")

    start_screening = st.button(
        "Start Screening",
        type="primary",
        use_container_width=True,
        disabled=image is None
    )


# -------------------- SCREENING RESULT --------------------

with right_col:

    st.markdown(
        '<div class="section-title">Screening Result</div>',
        unsafe_allow_html=True
    )

    if start_screening and image is not None:

        try:
            with st.spinner("Reviewing the uploaded image..."):

                model = load_screening_model()

                input_tensor = transform(image).unsqueeze(0)

                with torch.no_grad():
                    outputs = model(input_tensor)
                    probabilities = torch.softmax(outputs, dim=1)[0]

                predicted_index = torch.argmax(probabilities).item()
                predicted_class = CLASS_NAMES[predicted_index]
                confidence = probabilities[predicted_index].item() * 100

            st.success("Screening completed")

            st.markdown("**Screening Result**")
            st.subheader(predicted_class.replace("_", " "))

            st.metric(
                label="Confidence",
                value=f"{confidence:.2f}%"
            )

            st.markdown("**Class Probability**")

            for index, class_name in enumerate(CLASS_NAMES):
                probability = probabilities[index].item()
                st.write(
                    f"{class_name.replace('_', ' ')} — "
                    f"{probability * 100:.2f}%"
                )
                st.progress(float(probability))

        except FileNotFoundError:
            st.error(
                "Screening is temporarily unavailable. "
                "Please try again later."
            )

        except Exception:
            st.error(
                "Unable to complete screening. "
                "Please try another image or try again later."
            )

    else:
        st.info("Your screening result will appear here.")

        st.markdown("""
        **What to expect**

        - Upload a clear oral image.
        - Select Start Screening.
        - Review the screening result.
        - Consult a dental professional for evaluation.
        """)


# -------------------- DISCLAIMER --------------------

st.markdown("---")

st.markdown("""
<div class="note">
    <strong>Important Note:</strong>
    This platform provides image-based screening support
    and is not a substitute for professional dental
    examination or medical diagnosis.
</div>
""", unsafe_allow_html=True)


# -------------------- FOOTER --------------------

st.markdown("""
<div class="footer">
    Early Detection | Better Oral Health | A Healthier Smile
</div>
""", unsafe_allow_html=True)
