
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import threading
import time
import av

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="OralCare | Gum Health Screening",
    page_icon="",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #f7faf8;
}
.main-title {
    color: #176b50;
    font-size: 34px;
    font-weight: 700;
}
.subtitle {
    color: #53665d;
    font-size: 16px;
}
div.stButton > button {
    background-color: #16845b;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
}
div.stButton > button:hover {
    background-color: #106b49;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL CONFIGURATION ----------------

MODEL_PATH = "ResNet50_Gum_Disease_Final.pth"

CLASS_NAMES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Hypodontia",
    "Mouth_Ulcer",
    "Tooth_Discoloration"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Remove DataParallel prefix if present
    state_dict = {
        k.replace("module.", "", 1): v
        for k, v in state_dict.items()
    }

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


try:
    model = load_model()
except Exception as e:
    st.error("Unable to load the screening model.")
    st.code(str(e))
    st.stop()

# ---------------- LIVE CAMERA PROCESSOR ----------------

class GumCameraProcessor(VideoProcessorBase):

    def __init__(self):
        self.lock = threading.Lock()
        self.last_prediction = None
        self.last_confidence = None
        self.last_probabilities = None
        self.last_inference_time = 0

    def recv(self, frame):
        image = frame.to_ndarray(format="rgb24")

        # Predict approximately once per second
        if time.time() - self.last_inference_time >= 1:

            try:
                pil_image = Image.fromarray(image)
                input_tensor = transform(pil_image)
                input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

                with torch.inference_mode():
                    outputs = model(input_tensor)
                    probabilities = torch.softmax(outputs, dim=1)[0]

                confidence, predicted = torch.max(probabilities, dim=0)

                prediction = CLASS_NAMES[predicted.item()]
                confidence_value = float(confidence.item()) * 100

                probability_values = {
                    CLASS_NAMES[i]: round(
                        float(probabilities[i].item()) * 100, 2
                    )
                    for i in range(len(CLASS_NAMES))
                }

                with self.lock:
                    self.last_prediction = prediction
                    self.last_confidence = confidence_value
                    self.last_probabilities = probability_values

            except Exception:
                pass

            self.last_inference_time = time.time()

        return av.VideoFrame.from_ndarray(
            image,
            format="rgb24"
        )

# ---------------- APPLICATION HEADER ----------------

st.markdown(
    '<div class="main-title">OralCare | Gum Health Screening</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Live camera screening and oral condition classification.</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- CAMERA SCREENING ----------------

st.subheader("Live Camera Screening")

st.write(
    "Allow camera access and position the oral area clearly "
    "inside the camera view."
)

ctx = webrtc_streamer(
    key="gum-live-camera",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=GumCameraProcessor,
    media_stream_constraints={
        "video": {
            "facingMode": {"ideal": "environment"}
        },
        "audio": False
    },
    async_processing=True
)

# ---------------- LIVE RESULTS ----------------

st.divider()
st.subheader("Live Screening Result")

if ctx.state.playing and ctx.video_processor:

    processor = ctx.video_processor

    with processor.lock:
        prediction = processor.last_prediction
        confidence = processor.last_confidence
        probabilities = processor.last_probabilities

    if prediction is not None:

        st.success("Live prediction available")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Predicted Condition", prediction)

        with col2:
            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

        st.subheader("Class Probabilities")

        if probabilities:
            for class_name, value in probabilities.items():
                st.write(f"**{class_name}** — {value:.2f}%")
                st.progress(min(value / 100, 1.0))

    else:
        st.info("Waiting for the first camera prediction...")

else:
    st.info("Start the camera to begin live screening.")

st.divider()

st.caption(
    "This application provides model-based screening support only. "
    "It does not replace examination or diagnosis by a qualified dental professional."
)
