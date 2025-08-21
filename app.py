import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm

import warnings

warnings.filterwarnings("ignore")


# Load the trained model
def load_scene_model():
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=6)

    state_dict = torch.load("scene_classifier.pth", map_location="cpu")
    if isinstance(state_dict, dict):  # saved as state_dict
        model.load_state_dict(state_dict)
    else:  # saved as full model
        model = state_dict

    model.eval()
    return model


model = load_scene_model()

# Define class labels (same order as training)
class_labels = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

st.title("🌍 Scene Classification Web App")
st.write("Upload an image and the model will classify the scene type.")

# Define preprocessing (must match training)
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display uploaded image
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img_tensor = transform(img).unsqueeze(0)  # add batch dimension

    # Prediction
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    # Show results
    st.subheader("Prediction Probabilities")
    fig, ax = plt.subplots()
    ax.barh(class_labels, probabilities)
    for i, v in enumerate(probabilities):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center")
    plt.xlabel("Probability")
    st.pyplot(fig)

    # Show top prediction
    top_class = class_labels[np.argmax(probabilities)]
    st.success(f"Predicted Scene: **{top_class}**")
