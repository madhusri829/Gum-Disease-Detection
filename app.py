
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from pathlib import Path
import json

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="OralCare | Gum Health",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "ResNet50_Gum_Disease_Final.pth"
CLASS_PATH = BASE_DIR / "class_names.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_CLASSES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Hypodontia",
    "Mouth_Ulcer",
    "Tooth_Discoloration"
]

# ==================================================
# SESSION STATE
# ==================================================

if "page" not in st.session_state:
    st.session_state.page = "home"

if "result" not in st.session_state:
    st.session_state.result = None

if "result_source" not in st.session_state:
    st.session_state.result_source = None

# ==================================================
# PROFESSIONAL UI
# ==================================================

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
    min-height: 350px;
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
    font-size: 95px;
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

# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="topbar">
    <div class="brand">OralCare</div>
    <div class="brand-sub">Gum Health Screening Platform</div>
</div>
""", unsafe_allow_html=True)

# ==================================================
# CLASS NAMES
# ==================================================

def get_class_names():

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


CLASS_NAMES = get_class_names()

# ==================================================
# LOAD RESNET50 MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}"
        )

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES)
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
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

    model.to(DEVICE)
    model.eval()

    return model


# ==================================================
# IMAGE PREPROCESSING
# ==================================================

image_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])

# ==================================================
# PREDICTION FUNCTION
# ==================================================

def predict_image(image):

    model = load_model()

    image = image.convert("RGB")

    input_tensor = image_transform(image)

    input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        output = model(input_tensor)

        probabilities = torch.softmax(output, dim=1)[0]

    predicted_index = probabilities.argmax().item()

    result = {
        "class": CLASS_NAMES[predicted_index],
        "confidence": float(
            probabilities[predicted_index].item()
        ),
        "probabilities": probabilities.cpu().tolist()
    }

    return result


# ==================================================
# RESULT DISPLAY FUNCTION
# ==================================================

def display_result(result):

    st.success("Screening Completed")

    st.markdown(
        f"""
        <div class="result-box">
            <b>Predicted Condition</b>
            <h2>{result["class"].replace("_", " ")}</h2>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Prediction Confidence",
            f'{result["confidence"] * 100:.2f}%'
        )

    with col2:
        st.metric(
            "Number of Classes",
            len(CLASS_NAMES)
        )

    st.markdown("### Class Probabilities")

    for name, probability in zip(
        CLASS_NAMES,
        result["probabilities"]
    ):

        st.write(
            f'{name.replace("_", " ")} — '
            f'{probability * 100:.2f}%'
        )

        st.progress(float(probability))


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
                A digital oral screening platform for reviewing
                oral images and supporting early awareness of
                oral health conditions.
            </div>

        </div>
        """, unsafe_allow_html=True)

        st.write("")

        if st.button(
            "Start Screening",
            type="primary",
            use_container_width=True
        ):

            st.session_state.page = "screening"
            st.session_state.result = None
            st.session_state.result_source = None

            st.rerun()

    with right:

        st.markdown("""
        <div class="hero-visual">

            <div class="tooth-icon">🦷</div>

            <div class="visual-title">
                Your Oral Health Matters
            </div>

            <div class="visual-description">
                Camera-based and image-based screening
            </div>

        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### About OralCare")

    a, b, c = st.columns(3)

    with a:

        st.markdown("""
        <div class="section-card">
            <div class="section-title">01. Capture</div>
            <p class="muted">
                Capture an oral image using your camera.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with b:

        st.markdown("""
        <div class="section-card">
            <div class="section-title">02. Upload</div>
            <p class="muted">
                Select an existing image from your device.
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

    if st.button("Back to Home"):

        st.session_state.page = "home"
        st.session_state.result = None
        st.session_state.result_source = None

        st.rerun()

    st.markdown(
        '<div class="section-title">Gum Health Screening</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="muted">Choose a method to capture or select an oral image.</p>',
        unsafe_allow_html=True
    )

    camera_tab, upload_tab = st.tabs([
        "Camera Capture",
        "Upload Image"
    ])

    # ==================================================
    # CAMERA CAPTURE
    # ==================================================

    with camera_tab:

        st.markdown("### Capture Oral Image")

        st.write(
            "Allow camera access, position the oral area clearly "
            "and capture an image."
        )

        camera_image = st.camera_input(
            "Take a picture",
            key="oral_camera_capture"
        )

        if camera_image is not None:

            try:

                captured_image = Image.open(
                    camera_image
                ).convert("RGB")

                st.image(
                    captured_image,
                    caption="Captured Oral Image",
                    use_container_width=True
                )

                if st.button(
                    "Predict Captured Image",
                    type="primary",
                    use_container_width=True,
                    key="camera_predict"
                ):

                    try:

                        with st.spinner("Analyzing captured image..."):

                            result = predict_image(captured_image)

                            st.session_state.result = result
                            st.session_state.result_source = "camera"

                    except Exception as e:

                        st.error("Unable to complete screening.")
                        st.code(str(e))

            except Exception as e:

                st.error("Unable to read captured image.")
                st.code(str(e))

    # ==================================================
    # IMAGE UPLOAD
    # ==================================================

    with upload_tab:

        st.markdown("### Upload Oral Image")

        uploaded_file = st.file_uploader(
            "Choose an image from your device",
            type=["jpg", "jpeg", "png"],
            key="oral_upload"
        )

        uploaded_image = None

        if uploaded_file is not None:

            try:

                uploaded_image = Image.open(
                    uploaded_file
                ).convert("RGB")

                st.image(
                    uploaded_image,
                    caption="Uploaded Oral Image",
                    use_container_width=True
                )

            except Exception:

                st.error("Unable to read this image.")

        if st.button(
            "Predict Uploaded Image",
            type="primary",
            use_container_width=True,
            disabled=uploaded_image is None
        ):

            try:

                with st.spinner("Analyzing uploaded image..."):

                    result = predict_image(uploaded_image)

                    st.session_state.result = result
                    st.session_state.result_source = "upload"

            except Exception as e:

                st.error("Unable to complete screening.")
                st.code(str(e))

    # ==================================================
    # COMMON SCREENING RESULT
    # ==================================================

    st.divider()

    st.markdown("### Screening Result")

    if st.session_state.result is not None:

        if st.session_state.result_source == "camera":
            st.caption("Image source: Camera capture")

        elif st.session_state.result_source == "upload":
            st.caption("Image source: Uploaded image")

        display_result(st.session_state.result)

    else:

        st.info(
            "Capture or upload an oral image to view the screening result."
        )

    # ==================================================
    # MEDICAL DISCLAIMER
    # ==================================================

    st.markdown("""
    <div class="result-box">
        <b>Important Note</b><br>
        This platform provides image-based screening support.
        It is not a medical diagnosis. Consult a qualified
        dental professional for clinical evaluation.
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    OralCare | Early Detection | Better Oral Health
</div>
""", unsafe_allow_html=True)
