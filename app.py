
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image, ImageOps
from pathlib import Path
import json
import hashlib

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

.hero-label {
    color: #19764f;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 1px;
}

div.stButton > button {
    background-color: #19764f;
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 45px;
    font-weight: 650;
}

div.stButton > button:hover {
    background-color: #125b3c;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e0ebe3;
    border-radius: 12px;
    padding: 15px;
}

.footer {
    text-align: center;
    color: #71847a;
    font-size: 13px;
    padding: 20px 0;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

with st.container(border=True):

    st.markdown(
        '<div class="brand">OralCare</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-subtitle">'
        'Gum Health Screening Platform'
        '</div>',
        unsafe_allow_html=True
    )

# =====================================================
# CLASS NAMES
# =====================================================

def get_class_names():

    if not CLASS_PATH.exists():
        raise FileNotFoundError(
            "class_names.json is missing."
        )

    with open(CLASS_PATH, "r") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        return [
            name for name, index in
            sorted(
                data.items(),
                key=lambda item: int(item[1])
            )
        ]

    raise ValueError("Invalid class_names.json format.")


CLASS_NAMES = get_class_names()

if len(CLASS_NAMES) != 6:
    st.error("Expected exactly six disease classes.")
    st.stop()

# =====================================================
# LOAD RESNET50 MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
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

# Keep this normalization only if it matches
# the preprocessing used during model training.

image_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])

# =====================================================
# COMMON PREDICTION FUNCTION
# =====================================================

def predict_image(image):

    model = load_model()

    # Correct EXIF orientation
    image = ImageOps.exif_transpose(image)

    # Standard RGB conversion
    image = image.convert("RGB")

    # Image fingerprint
    image_hash = hashlib.sha256(
        image.tobytes()
    ).hexdigest()

    image_size = image.size

    # Same transformation for both inputs
    image_tensor = image_transform(image)

    # Tensor fingerprint before device transfer
    tensor_hash = hashlib.sha256(
        image_tensor.contiguous().numpy().tobytes()
    ).hexdigest()

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    # Model prediction
    with torch.inference_mode():

        output = model(image_tensor)

        probabilities = torch.softmax(
            output, dim=1
        )[0]

    predicted_index = probabilities.argmax().item()

    return {
        "class": CLASS_NAMES[predicted_index],

        "confidence": float(
            probabilities[predicted_index].item()
        ),

        "probabilities": probabilities.cpu().tolist(),

        "image_hash": image_hash,

        "tensor_hash": tensor_hash,

        "image_size": image_size
    }


# =====================================================
# RESULT DISPLAY
# =====================================================

def display_result(result):

    st.success("Screening completed successfully.")

    st.subheader("Predicted Condition")

    st.title(result["class"].replace("_", " "))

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

    # =================================================
    # IMAGE VERIFICATION
    # =================================================

    with st.expander("Image Verification Details"):

        st.write(
            "Image dimensions:",
            result["image_size"]
        )

        st.write("Image fingerprint:")

        st.code(result["image_hash"])

        st.write("Model input fingerprint:")

        st.code(result["tensor_hash"])


# =====================================================
# HOME PAGE
# =====================================================

if st.session_state.page == "home":

    left, right = st.columns(
        [1.35, 1],
        gap="large"
    )

    with left:

        with st.container(border=True):

            st.markdown(
                '<div class="hero-label">'
                'ORAL HEALTH AWARENESS'
                '</div>',
                unsafe_allow_html=True
            )

            st.title("A Healthier Smile. Starts Here.")

            st.write(
                "A digital oral screening platform for reviewing "
                "oral images and supporting early awareness of "
                "oral health conditions."
            )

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

        with st.container(border=True):

            st.markdown(
                "<h1 style='text-align:center;'>🦷</h1>",
                unsafe_allow_html=True
            )

            st.markdown("### Your Oral Health Matters")

            st.write(
                "Camera-based and image-based screening"
            )

    st.write("")

    st.subheader("About OralCare")

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.markdown("### 01. Capture")
            st.write(
                "Capture an oral image using your camera."
            )

    with col2:
        with st.container(border=True):
            st.markdown("### 02. Upload")
            st.write(
                "Select an existing image from your device."
            )

    with col3:
        with st.container(border=True):
            st.markdown("### 03. Review")
            st.write(
                "View the predicted condition and probabilities."
            )


# =====================================================
# SCREENING PAGE
# =====================================================

elif st.session_state.page == "screening":

    if st.button("Back to Home"):

        st.session_state.page = "home"
        st.session_state.result = None
        st.session_state.result_source = None

        st.rerun()

    st.title("Gum Health Screening")

    st.write(
        "Capture an oral image or upload an existing image."
    )

    camera_tab, upload_tab = st.tabs([
        "Camera Capture",
        "Upload Image"
    ])

    # =================================================
    # CAMERA CAPTURE
    # =================================================

    with camera_tab:

        st.subheader("Camera Capture")

        st.write(
            "Allow camera permission in your browser "
            "to capture an oral image."
        )

        camera_image = st.camera_input(
            "Capture Oral Image",
            key="oral_camera_capture"
        )

        if camera_image is not None:

            try:

                captured_image = Image.open(
                    camera_image
                )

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

                        with st.spinner(
                            "Analyzing captured image..."
                        ):

                            result = predict_image(
                                captured_image
                            )

                            st.session_state.result = result
                            st.session_state.result_source = "camera"

                    except Exception as error:

                        st.error("Prediction failed.")
                        st.exception(error)

            except Exception as error:

                st.error("Unable to read captured image.")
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
                )

                st.image(
                    uploaded_image,
                    caption="Uploaded Oral Image",
                    use_container_width=True
                )

                if st.button(
                    "Predict Uploaded Image",
                    type="primary",
                    use_container_width=True,
                    key="upload_predict"
                ):

                    try:

                        with st.spinner(
                            "Analyzing uploaded image..."
                        ):

                            result = predict_image(
                                uploaded_image
                            )

                            st.session_state.result = result
                            st.session_state.result_source = "upload"

                    except Exception as error:

                        st.error("Prediction failed.")
                        st.exception(error)

            except Exception as error:

                st.error("Unable to read the selected image.")
                st.exception(error)

    # =================================================
    # COMMON RESULT SECTION
    # =================================================

    st.divider()

    st.subheader("Screening Result")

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

st.divider()

st.markdown(
    '<div class="footer">'
    'OralCare | Early Detection | Better Oral Health'
    '</div>',
    unsafe_allow_html=True
)
