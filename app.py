
import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="OralCare | Gum Health",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ResNet50_Gum_Disease_Final.pth"
CLASS_PATH = BASE_DIR / "class_names.json"
BANNER_PATH = BASE_DIR / "assets" / "dental_banner.png"

DEFAULT_CLASSES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Hypodontia",
    "Mouth_Ulcer",
    "Tooth_Discoloration"
]

# ---------------- PROFESSIONAL UI DESIGN ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f5faf7;
    color: #183b30;
}

.block-container {
    max-width: 1450px;
    padding-top: 1rem;
    padding-bottom: 1.5rem;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.top-banner {
    background: linear-gradient(100deg, #e7f7ef, #ffffff, #d7f1e4);
    border: 1px solid #d8eae0;
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 15px;
}

.brand {
    color: #075c3e;
    font-size: 2.2rem;
    font-weight: 700;
}

.tagline {
    color: #547365;
    font-size: 1rem;
}

.nav-bar {
    background: #075c3e;
    color: white;
    border-radius: 10px;
    padding: 13px 20px;
    margin: 12px 0 22px 0;
    font-weight: 600;
}

.section-card {
    background: white;
    border: 1px solid #d9e9e1;
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 3px 14px rgba(14,72,49,0.045);
}

.section-heading {
    background: #075c3e;
    color: white;
    border-radius: 11px;
    padding: 14px 16px;
    font-size: 1.15rem;
    font-weight: 700;
    margin-bottom: 18px;
}

.result-panel {
    background: #e6f7ed;
    border: 1px solid #b8e6ca;
    border-radius: 13px;
    padding: 22px;
    margin: 12px 0 20px 0;
}

.result-name {
    color: #075c3e;
    font-size: 1.55rem;
    font-weight: 700;
}

.muted {
    color: #60786d;
    font-size: 0.93rem;
}

.tip-panel {
    background: #eff9f3;
    border: 1px solid #cce9d8;
    border-radius: 12px;
    padding: 16px;
    margin-top: 18px;
    color: #285a45;
}

.footer-bar {
    background: #075c3e;
    color: white;
    padding: 17px;
    border-radius: 12px;
    text-align: center;
    margin-top: 25px;
    font-weight: 500;
}

div[data-testid="stFileUploader"] {
    background: #fbfefd;
    border: 1.5px dashed #a9cfc0;
    border-radius: 14px;
    padding: 14px;
}

div.stButton > button {
    width: 100%;
    min-height: 3.1rem;
    background: #08794f;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    font-size: 1rem;
}

div.stButton > button:hover {
    background: #056641;
    color: white;
    border: none;
}

div[data-testid="stImage"] img {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

if BANNER_PATH.exists():
    st.image(str(BANNER_PATH), use_container_width=True)
else:
    st.markdown("""
    <div class="top-banner">
        <div class="brand">🦷 OralCare | Gum Health Screening</div>
        <div class="tagline">
            Healthy gums. Healthy you.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="nav-bar">
    🏠 &nbsp; Home
    &nbsp;&nbsp;&nbsp; │ &nbsp;&nbsp;
    ⓘ &nbsp; About
    &nbsp;&nbsp;&nbsp; │ &nbsp;&nbsp;
    ♥ &nbsp; Oral Health Tips
</div>
""", unsafe_allow_html=True)

# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_screening_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Screening service unavailable.")

    classes = DEFAULT_CLASSES

    if CLASS_PATH.exists():
        try:
            with open(CLASS_PATH, "r", encoding="utf-8") as f:
                loaded_classes = json.load(f)

            if isinstance(loaded_classes, list):
                classes = loaded_classes

            elif isinstance(loaded_classes, dict):
                if all(str(k).isdigit() for k in loaded_classes):
                    classes = [
                        loaded_classes[str(i)]
                        for i in range(len(loaded_classes))
                    ]
                else:
                    classes = [
                        k for k, v in sorted(
                            loaded_classes.items(),
                            key=lambda item: item[1]
                        )
                    ]

        except Exception:
            classes = DEFAULT_CLASSES

    if len(classes) != 6:
        classes = DEFAULT_CLASSES

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu"
        )

    if isinstance(checkpoint, dict):
        for key in ["state_dict", "model_state_dict", "model"]:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break

    cleaned_state = {}

    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key.replace("module.", "", 1)

        cleaned_state[key] = value

    model.load_state_dict(cleaned_state, strict=True)
    model.eval()

    return model, classes


# ---------------- IMAGE PREPROCESSING ----------------

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------- MAIN APPLICATION ----------------

left_col, right_col = st.columns(
    [0.82, 1.38],
    gap="large"
)

# ---------------- LEFT: IMAGE UPLOAD ----------------

with left_col:

    st.markdown(
        '<div class="section-card">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">☁️ &nbsp; Upload Oral Image</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="muted" style="text-align:center;">'
        'Upload a clear image of your gums for screening.'
        '</p>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an oral image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    original_image = None

    if uploaded_file is not None:

        try:
            original_image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                original_image,
                caption="Uploaded Oral Image",
                use_container_width=True
            )

        except Exception:
            st.error("Unable to open this image. Please upload another.")

    else:

        st.markdown("""
        <div class="tip-panel" style="text-align:center;">
            <div style="font-size:2.5rem;">🦷</div>
            <b>Your oral image preview will appear here.</b>
            <p class="muted">
                Select a clear, well-lit image.
            </p>
        </div>
        """, unsafe_allow_html=True)

    start_screening = st.button(
        "⌕  Start Screening",
        type="primary",
        disabled=original_image is None,
        use_container_width=True
    )

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------- RIGHT: SCREENING RESULT ----------------

with right_col:

    st.markdown(
        '<div class="section-card">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">▥ &nbsp; Screening Result</div>',
        unsafe_allow_html=True
    )

    if start_screening and original_image is not None:

        try:

            with st.spinner("Reviewing your oral image..."):

                model, class_names = load_screening_model()

                input_tensor = image_transform(
                    original_image
                ).unsqueeze(0)

                with torch.inference_mode():

                    outputs = model(input_tensor)

                    probabilities = torch.softmax(
                        outputs,
                        dim=1
                    )[0]

                predicted_index = int(
                    torch.argmax(probabilities).item()
                )

                predicted_class = class_names[predicted_index]

                confidence = (
                    float(probabilities[predicted_index].item()) * 100
                )

            st.session_state["screening_result"] = {
                "class_names": class_names,
                "probabilities": probabilities.tolist(),
                "predicted_class": predicted_class,
                "confidence": confidence
            }

        except FileNotFoundError:
            st.error(
                "Screening is temporarily unavailable. Please try again later."
            )

        except Exception:
            st.error(
                "Unable to complete screening. Please check your image and try again."
            )

    result = st.session_state.get("screening_result")

    if result:

        display_name = result["predicted_class"].replace("_", " ")

        st.markdown(f"""
        <div class="result-panel">
            <div class="result-name">
                Gum Condition: {display_name}
            </div>
            <div style="color:#285a45;font-size:1.05rem;font-weight:600;">
                Confidence: {result["confidence"]:.2f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Class Probabilities")

        for class_name, probability in zip(
            result["class_names"],
            result["probabilities"]
        ):

            percentage = float(probability) * 100

            label_col, bar_col, value_col = st.columns(
                [1.2, 2.2, 0.55]
            )

            with label_col:
                st.write(class_name.replace("_", " "))

            with bar_col:
                st.progress(
                    min(max(float(probability), 0.0), 1.0)
                )

            with value_col:
                st.write(f"{percentage:.1f}%")

    else:

        st.markdown("""
        <div class="result-panel" style="text-align:center;padding:35px 18px;">
            <div style="font-size:2.5rem;">🩺</div>
            <div class="result-name">
                Your Screening Result
            </div>
            <p class="muted">
                Upload an oral image and select Start Screening.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### What to expect")

        st.write("• A clear screening result")
        st.write("• Visual class probability breakdown")
        st.write("• Simple oral-health guidance")

    st.markdown("""
    <div class="tip-panel">
        <b>ⓘ Important Note</b>
        <br>
        This screening is for informational purposes only
        and is not a medical diagnosis. Please consult a
        qualified dental professional for examination and treatment.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer-bar">
    ♡ &nbsp; Early Detection
    &nbsp;&nbsp; │ &nbsp;&nbsp;
    🦷 &nbsp; Better Oral Health
    &nbsp;&nbsp; │ &nbsp;&nbsp;
    A Healthier Smile
</div>
""", unsafe_allow_html=True)
