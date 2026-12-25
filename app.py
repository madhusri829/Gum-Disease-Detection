%%writefile app.py

import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import json
import os

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="OralCare | Gum Disease Screening",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "ResNet50_Gum_Disease_Final.pth"
CLASS_PATH = "class_names.json"

# ---------------- PROFESSIONAL DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f5f8f6;
}

[data-testid="stHeader"] {
    background-color: transparent;
}

.main-title {
    color: #126b50;
    font-size: 34px;
    font-weight: 800;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.section-title {
    color: #145c46;
    font-size: 21px;
    font-weight: 700;
}

.result-card {
    background: white;
    padding: 24px;
    border-radius: 15px;
    border: 1px solid #dce9e1;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 13px;
    border: 1px solid #dce9e1;
}

div.stButton > button {
    background-color: #16845d;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #106b4a;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #eaf4ee;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file not found.")

    if not os.path.exists(CLASS_PATH):
        raise FileNotFoundError("Class names file not found.")

    with open(CLASS_PATH, "r") as f:
        classes = json.load(f)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model, classes

try:
    model, class_names = load_model()
    model_ready = True
except Exception as e:
    model_ready = False
    st.error(f"Unable to load model: {e}")

# ---------------- TRANSFORMATION ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🦷 OralCare")
    st.caption("Gum Disease Screening Platform")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("**01  Image Screening**")
    st.markdown("02  Classification Results")
    st.markdown("03  About the Model")

    st.divider()

    st.markdown("### Model Information")
    st.write("Architecture: ResNet50")
    st.write("Input Size: 224 × 224")
    st.write("Classification Classes: 6")

    st.divider()

    st.caption("OralCare | Research Project")

# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">Gum Disease Screening</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">A digital platform for reviewing oral images and supporting awareness of oral health conditions.</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# ---------------- UPLOAD SECTION ----------------

st.markdown(
    '<div class="section-title">01 | Upload Oral Image</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1, 1], gap="large")

with left:
    uploaded_file = st.file_uploader(
        "Select an oral image",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear oral image in JPG or PNG format."
    )

    st.caption("Supported formats: JPG, JPEG and PNG")

with right:
    st.info(
        "For better image assessment, upload a clear, "
        "well-lit oral image."
    )

# ---------------- PREDICTION ----------------

if uploaded_file and model_ready:

    image = Image.open(uploaded_file).convert("RGB")

    st.divider()

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("### Uploaded Image")
        st.image(
            image,
            use_container_width=True
        )

    with col2:
        st.markdown("### Screening")

        if st.button(
            "Start Screening",
            use_container_width=True
        ):

            with st.spinner("Processing oral image..."):

                input_tensor = transform(image).unsqueeze(0)

                with torch.no_grad():
                    output = model(input_tensor)
                    probabilities = torch.softmax(
                        output, dim=1
                    )[0]

                predicted_index = probabilities.argmax().item()
                predicted_class = class_names[predicted_index]
                confidence = probabilities[predicted_index].item() * 100

                st.session_state["result"] = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "probabilities": probabilities.tolist()
                }

    # ---------------- RESULTS ----------------

    if "result" in st.session_state:

        result = st.session_state["result"]

        st.divider()

        st.markdown(
            '<div class="section-title">02 | Screening Results</div>',
            unsafe_allow_html=True
        )

        r1, r2 = st.columns(2)

        with r1:
            st.markdown(
                f"""
                <div class="result-card">
                    <p style="color:#64748b;">Predicted Category</p>
                    <h2 style="color:#126b50;">
                    {result['class']}
                    </h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        with r2:
            st.markdown(
                f"""
                <div class="result-card">
                    <p style="color:#64748b;">Model Confidence Score</p>
                    <h2 style="color:#126b50;">
                    {result['confidence']:.2f}%
                    </h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.write("")

        st.markdown("### Class-wise Probability")

        for name, probability in zip(
            class_names,
            result["probabilities"]
        ):
            st.write(f"**{name}**")
            st.progress(float(probability))

            st.caption(f"{probability * 100:.2f}%")

        st.warning(
            "This model provides an image-based classification result "
            "for research and preliminary awareness. It does not "
            "provide a medical diagnosis. Consult a qualified dental "
            "professional for clinical assessment."
        )

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#64748b;padding:15px;">
        <b style="color:#126b50;">OralCare</b><br>
        Gum Disease Detection Research Platform<br>
        Supporting oral health awareness through image classification.
    </div>
    """,
    unsafe_allow_html=True
)
