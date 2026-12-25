
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from pathlib import Path
import json

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="OralCare | Gum Health",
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

# ---------------- SESSION STATE ----------------

if "page" not in st.session_state:
    st.session_state.page = "home"

if "result" not in st.session_state:
    st.session_state.result = None

# ---------------- PROFESSIONAL UI ----------------

st.markdown("""
<style>
.stApp {
    background: #f5f9f6;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.brand {
    font-size: 30px;
    font-weight: 750;
    color: #176447;
    letter-spacing: -1px;
}

.brand-sub {
    color: #71847a;
    font-size: 13px;
}

.topbar {
    background: white;
    padding: 17px 25px;
    border: 1px solid #e2ebe5;
    border-radius: 13px;
    margin-bottom: 25px;
}

.hero {
    background: linear-gradient(120deg, #e6f3eb, #f7fbf8);
    border: 1px solid #dcebe1;
    border-radius: 22px;
    padding: 55px 38px;
    min-height: 390px;
}

.hero-title {
    color: #174d3b;
    font-size: 42px;
    font-weight: 750;
    line-height: 1.2;
}

.hero-description {
    color: #5d7468;
    font-size: 17px;
    line-height: 1.8;
    margin-top: 18px;
}

.hero-visual {
    background: white;
    border: 1px solid #dcebe1;
    border-radius: 22px;
    padding: 38px 20px;
    text-align: center;
    min-height: 300px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.tooth-icon {
    font-size: 105px;
}

.visual-title {
    color: #176447;
    font-size: 22px;
    font-weight: 700;
    margin-top: 12px;
}

.visual-description {
    color: #71847a;
    font-size: 14px;
    margin-top: 8px;
}

.section-card {
    background: white;
    border: 1px solid #e0eae3;
    border-radius: 16px;
    padding: 25px;
}

.section-title {
    color: #174d3b;
    font-size: 23px;
    font-weight: 700;
}

.muted {
    color: #71847a;
    font-size: 14px;
}

.stButton > button {
    background: #19764f;
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 46px;
    font-weight: 650;
}

.stButton > button:hover {
    background: #125b3c;
    color: white;
    border: none;
}

div[data-testid="stFileUploader"] {
    background: #f8fbf9;
    border: 1px dashed #a7c5b2;
    border-radius: 12px;
    padding: 15px;
}

.result-box {
    background: #edf6f0;
    border-left: 4px solid #19764f;
    padding: 18px;
    border-radius: 9px;
    margin: 12px 0;
}

.footer {
    text-align: center;
    color: #71847a;
    padding: 25px 0 5px;
    font-size: 13px;
}

div[data-testid="stMetric"] {
    background: #f5faf6;
    border: 1px solid #e0ebe3;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown("""
<div class="topbar">
    <div class="brand">OralCare</div>
    <div class="brand-sub">Gum Health Screening Platform</div>
</div>
""", unsafe_allow_html=True)


# ---------------- CLASS NAMES ----------------

def get_class_names():
    if not CLASS_PATH.exists():
        return DEFAULT_CLASSES

    with open(CLASS_PATH, "r") as f:
        data = json.load(f)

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


CLASS_NAMES = get_class_names()


# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file is missing.")

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES)
    )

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

    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict)
    model.eval()

    return model


# ---------------- IMAGE TRANSFORM ----------------

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# PAGE 1: HOME
# ==================================================

if st.session_state.page == "home":

    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.markdown("""
        <div class="hero">
            <div style="color:#19764f;font-weight:700;">
                ORAL HEALTH AWARENESS
            </div>
            <div class="hero-title">
                A Healthier Smile<br>
                Starts Here.
            </div>
            <div class="hero-description">
                Review oral images through a simple gum health
                screening platform. Upload an image and view
                the screening results in a clear and organized way.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        if st.button("Start Screening", type="primary",
                     use_container_width=True):
            st.session_state.page = "screening"
            st.session_state.result = None
            st.rerun()

    with right:
        st.markdown("""
        <div class="hero-visual">
            <div class="tooth-icon">🦷</div>
            <div class="visual-title">Your Oral Health Matters</div>
            <div class="visual-description">
                Simple image-based gum health screening
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("### About OralCare")

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="section-card">
            <div class="section-title">01. Upload</div>
            <p class="muted">
                Select a clear oral image from your device.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="section-card">
            <div class="section-title">02. Screen</div>
            <p class="muted">
                Submit the image for gum health screening.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="section-card">
            <div class="section-title">03. Review</div>
            <p class="muted">
                View the predicted condition and probabilities.
            </p>
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# PAGE 2: SCREENING
# ==================================================

elif st.session_state.page == "screening":

    if st.button("← Back to Home"):
        st.session_state.page = "home"
        st.session_state.result = None
        st.rerun()

    st.markdown(
        '<div class="section-title">Gum Health Screening</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="muted">Upload an oral image to begin your screening.</p>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Upload Oral Image")

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
            key="oral_upload"
        )

        image = None

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(
                image,
                caption="Uploaded Oral Image",
                use_container_width=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

        start = st.button(
            "Start Screening",
            type="primary",
            use_container_width=True,
            disabled=image is None
        )

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Screening Result")

        if start and image is not None:
            try:
                with st.spinner("Reviewing image..."):
                    model = load_model()
                    input_tensor = image_transform(image).unsqueeze(0)

                    with torch.no_grad():
                        output = model(input_tensor)
                        probabilities = torch.softmax(output, dim=1)[0]

                    predicted_index = probabilities.argmax().item()

                    st.session_state.result = {
                        "class": CLASS_NAMES[predicted_index],
                        "confidence": probabilities[predicted_index].item(),
                        "probabilities": probabilities.tolist()
                    }

            except FileNotFoundError:
                st.error(
                    "Screening is temporarily unavailable. "
                    "Please try again later."
                )

            except Exception:
                st.error(
                    "Unable to complete screening. "
                    "Please check the image and try again."
                )

        result = st.session_state.result

        if result is not None:
            st.success("Screening Completed")

            st.markdown(
                f'<div class="result-box"><b>Predicted Condition</b>'
                f'<h2>{result["class"].replace("_", " ")}</h2></div>',
                unsafe_allow_html=True
            )

            st.metric(
                "Prediction Confidence",
                f'{result["confidence"] * 100:.2f}%'
            )

            st.markdown("### Class Probabilities")

            for name, probability in zip(
                CLASS_NAMES, result["probabilities"]
            ):
                st.write(
                    f'{name.replace("_", " ")} — '
                    f'{probability * 100:.2f}%'
                )
                st.progress(float(probability))

        else:
            st.info(
                "Your screening result will appear here "
                "after you submit an image."
            )

        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("""
    <div class="result-box">
        <b>Important Note</b><br>
        This platform provides image-based screening support.
        It is not a medical diagnosis. Consult a qualified
        dental professional for clinical evaluation.
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    OralCare | Early Detection | Better Oral Health
</div>
""", unsafe_allow_html=True)
