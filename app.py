
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from pathlib import Path
import json

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="OralCare | Gum Health Screening",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "ResNet50_Gum_Disease_Final.pth"
CLASS_PATH = BASE_DIR / "class_names.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DEFAULT_CLASSES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Hypodontia",
    "Mouth_Ulcer",
    "Tooth_Discoloration"
]

# =====================================================
# SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "home"

if "result" not in st.session_state:
    st.session_state.result = None

if "result_source" not in st.session_state:
    st.session_state.result_source = None

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f9f6;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.brand {
    color: #176447;
    font-size: 30px;
    font-weight: 750;
    letter-spacing: -1px;
}

.brand-subtitle {
    color: #71847a;
    font-size: 14px;
}

.topbar {
    background: white;
    padding: 18px 25px;
    border: 1px solid #e0ebe3;
    border-radius: 14px;
    margin-bottom: 28px;
}

.hero-card {
    background: linear-gradient(120deg, #e6f3eb, #f7fbf8);
    border: 1px solid #dcebe1;
    border-radius: 20px;
    padding: 45px 35px;
    min-height: 310px;
}

.hero-label {
    color: #19764f;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 1px;
}

.hero-heading {
    color: #174d3b;
    font-size: 40px;
    font-weight: 750;
    line-height: 1.2;
    margin-top: 20px;
}

.hero-description {
    color: #5d7468;
    font-size: 16px;
    line-height: 1.8;
    margin-top: 18px;
}

.visual-card {
    background: white;
    border: 1px solid #dcebe1;
    border-radius: 20px;
    min-height: 310px;
    padding: 35px 20px;
    text-align: center;
}

.visual-title {
    color: #176447;
    font-size: 22px;
    font-weight: 700;
}

.visual-description {
    color: #71847a;
    font-size: 14px;
}

.feature-card {
    background: white;
    border: 1px solid #e0ebe3;
    border-radius: 14px;
    padding: 22px;
    min-height: 130px;
}

.feature-title {
    color: #176447;
    font-size: 19px;
    font-weight: 700;
}

.feature-description {
    color: #71847a;
    font-size: 14px;
    margin-top: 10px;
}

.section-heading {
    color: #174d3b;
    font-size: 25px;
    font-weight: 700;
}

.stButton > button {
    background-color: #19764f;
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 45px;
    font-weight: 650;
}

.stButton > button:hover {
    background-color: #125b3c;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e0ebe3;
    border-radius: 12px;
    padding: 16px;
}

.footer {
    text-align: center;
    color: #71847a;
    font-size: 13px;
    padding: 25px 0 5px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="topbar">
    <div class="brand">OralCare</div>
    <div class="brand-subtitle">
        Gum Health Screening Platform
    </div>
</div>
""", unsafe_allow_html=True)

# =====================================================
# CLASS NAMES
# =====================================================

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

# =====================================================
# LOAD RESNET50 MODEL
# =====================================================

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

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        elif (
            "model" in checkpoint
            and isinstance(checkpoint["model"], dict)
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


# =====================================================
# IMAGE PREPROCESSING
# =====================================================

image_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])

# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_image(image):

    model = load_model()

    image = image.convert("RGB")

    image_tensor = image_transform(image)

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        output = model(image_tensor)

        probabilities = torch.softmax(output, dim=1)[0]

    predicted_index = probabilities.argmax().item()

    return {
        "class": CLASS_NAMES[predicted_index],
        "confidence": float(
            probabilities[predicted_index].item()
        ),
        "probabilities": probabilities.cpu().tolist()
    }


# =====================================================
# DISPLAY RESULT
# =====================================================

def display_result(result):

    st.success("Screening completed successfully.")

    predicted_class = result["class"].replace("_", " ")

    st.subheader("Predicted Condition")

    st.markdown(f"## {predicted_class}")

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
            f"{name.replace('_', ' ')} — "
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))


# =====================================================
# HOME PAGE
# =====================================================

if st.session_state.page == "home":

    left, right = st.columns([1.35, 1], gap="large")

    with left:

        st.markdown("""
        <div class="hero-card">

            <div class="hero-label">
                ORAL HEALTH AWARENESS
            </div>

            <div class="hero-heading">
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
        <div class="visual-card">

            <div style="font-size:95px; margin-top:25px;">
                🦷
            </div>

            <div class="visual-title">
                Your Oral Health Matters
            </div>

            <br>

            <div class="visual-description">
                Camera-based and image-based screening
            </div>

        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown(
        '<div class="section-heading">About OralCare</div>',
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="feature-card">
            <div class="feature-title">01. Capture</div>
            <div class="feature-description">
                Capture an oral image using your camera.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="feature-card">
            <div class="feature-title">02. Upload</div>
            <div class="feature-description">
                Select an existing image from your device.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="feature-card">
            <div class="feature-title">03. Review</div>
            <div class="feature-description">
                View the predicted condition and probabilities.
            </div>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# SCREENING PAGE
# =====================================================

elif st.session_state.page == "screening":

    if st.button("Back to Home"):

        st.session_state.page = "home"
        st.session_state.result = None
        st.session_state.result_source = None

        st.rerun()

    st.markdown(
        '<div class="section-heading">Gum Health Screening</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Capture an oral image or upload an existing image."
    )

    camera_tab, upload_tab = st.tabs([
        "Camera Capture",
        "Upload Image"
    ])

    # =================================================
    # CAMERA CAPTURE
    # BUILT-IN CAMERA AND EXTERNAL USB WEBCAM
    # =================================================

    with camera_tab:

        st.subheader("Camera Capture")

        st.write(
            "Connect your built-in camera or external USB webcam. "
            "Allow camera access in your browser."
        )

        st.info(
            "If multiple cameras are connected, select your "
            "preferred webcam in your browser's camera settings."
        )

        camera_image = st.camera_input(
            "Capture Oral Image",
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

                    with st.spinner("Analyzing captured image..."):

                        result = predict_image(captured_image)

                        st.session_state.result = result
                        st.session_state.result_source = "camera"

                    st.success("Prediction completed.")

            except Exception as error:

                st.error("Unable to process camera image.")
                st.exception(error)

    # =================================================
    # IMAGE UPLOAD
    # =================================================

    with upload_tab:

        st.subheader("Upload Oral Image")

        uploaded_file = st.file_uploader(
            "Choose an image from your device",
            type=["jpg", "jpeg", "png"],
            key="oral_image_upload"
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

                st.error("Unable to read the selected image.")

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

                st.success("Prediction completed.")

            except Exception as error:

                st.error("Unable to process uploaded image.")
                st.exception(error)

    # =================================================
    # COMMON RESULT SECTION
    # =================================================

    st.divider()

    st.markdown(
        '<div class="section-heading">Screening Result</div>',
        unsafe_allow_html=True
    )

    if st.session_state.result is not None:

        if st.session_state.result_source == "camera":
            st.caption("Image source: Camera capture")

        elif st.session_state.result_source == "upload":
            st.caption("Image source: Uploaded image")

        display_result(st.session_state.result)

    else:

        st.info(
            "Capture or upload an oral image to view the result."
        )

    st.warning(
        "This platform provides image-based screening support "
        "and is not a medical diagnosis. Consult a qualified "
        "dental professional for clinical evaluation."
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    '<div class="footer">'
    'OralCare | Early Detection | Better Oral Health'
    '</div>',
    unsafe_allow_html=True
)
