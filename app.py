
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import json
import os

st.set_page_config(
    page_title="Gum Disease Detection",
    page_icon="🦷",
    layout="centered"
)

MODEL_PATH = "ResNet50_Gum_Disease_Final.pth"
CLASS_PATH = "class_names.json"

@st.cache_resource
def load_model():

    with open(CLASS_PATH, "r") as f:
        classes = json.load(f)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))

    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model, classes

model, class_names = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

st.title("🦷 Gum Disease Detection")
st.write(
    "Upload an oral image to view the model's predicted category."
)

st.info(
    "This tool supports preliminary image screening and is not "
    "a substitute for examination or diagnosis by a dental professional."
)

uploaded_file = st.file_uploader(
    "Upload oral image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Oral Image",
        use_container_width=True
    )

    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    predicted_index = probabilities.argmax().item()

    st.subheader("Screening Result")

    st.success(class_names[predicted_index])

    confidence = probabilities[predicted_index].item() * 100

    st.metric("Prediction Confidence", f"{confidence:.2f}%")

    st.subheader("Class Probabilities")

    for name, probability in zip(class_names, probabilities):
        st.write(f"{name}: {probability.item()*100:.2f}%")
        st.progress(float(probability.item()))
