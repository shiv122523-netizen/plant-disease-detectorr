import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
from pathlib import Path


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌱",
    layout="centered"
)


# -----------------------------
# Load trained model
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "plant_disease_model.keras"

model = tf.keras.models.load_model(MODEL_PATH)


# -----------------------------
# Class names
# -----------------------------

classes = [
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
    "blast",
    "brown_spot",
    "dead_heart",
    "downy_mildew",
    "hispa",
    "normal",
    "tungro"
]


# -----------------------------
# Title
# -----------------------------

st.title("🌱 Plant Disease Detector")

st.write(
    "Upload a rice leaf image and the CNN model "
    "will predict the possible disease."
)


# -----------------------------
# Upload image
# -----------------------------

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)


# -----------------------------
# Prediction
# -----------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Leaf",
        use_container_width=True
    )

    # Resize image
    image_resized = image.resize((128, 128))

    # Convert to NumPy
    image_array = np.array(image_resized)

    # Normalize
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Prediction
    prediction = model.predict(image_array)

    # Get predicted class
    predicted_class = np.argmax(prediction[0])

    # Get confidence
    confidence = np.max(prediction[0]) * 100

    # Display result
    st.success(
        f"Predicted Disease: {classes[predicted_class]}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )