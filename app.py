import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Set page config
st.set_page_config(page_title="Defect Detection", layout="centered")

st.title("3D Printing Defect Detection")

# Class labels from the VGG16 training dataset.
CLASS_NAMES = ['Cracking', 'Layer_shifting', 'Off_platform', 'Stringing', 'Warping']

from tensorflow.keras.applications.vgg16 import preprocess_input

# Load model
@st.cache_resource
def load_trained_model(model_path):
    return tf.keras.models.load_model(
        model_path,
        custom_objects={"preprocess_input": preprocess_input},
        safe_mode=False
    )

model = None
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "model.keras")

if not os.path.exists(model_path):
    st.warning("VGG16 model not found. Please place 'model.keras' in this directory.")
else:
    try:
        model = load_trained_model(model_path)
    except Exception as e:
        st.error(f"Failed to load model: {e}")

# File uploader
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if model is not None:
        # The model already includes a Lambda(preprocess_input) layer,
        # so pass raw RGB float32 pixel values in [0, 255].
        img = image.resize((224, 224))
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)

        # Make prediction
        predictions = model.predict(img_array)
        predicted_idx = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = float(np.max(predictions[0]) * 100)

        # Display result & accuracy/confidence
        st.subheader("Results")
        st.write(f"**Prediction:** {predicted_class}")
        st.write(f"**Accuracy / Confidence:** {confidence:.2f}%")
