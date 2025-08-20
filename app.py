import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the trained model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("cervical_cnn_light.h5")
    return model

model = load_model()

st.title("🧬 Cervical Cancer Detection with CNN")
st.warning("⚠️ Disclaimer: This app is for **educational purposes only**. "
           "It is **not a substitute for professional medical advice, diagnosis, or treatment**. "
           "Always consult a qualified healthcare provider for medical concerns.")
st.write("Upload a cervical cell image to predict whether it's cancerous or not.")

# Map raw classes into binary labels
binary_labels = {
    0: "Cancerous",
    1: "Cancerous",
    2: "Cancerous",
    3: "Not Cancerous",
    4: "Not Cancerous"
}

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Load and preprocess image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = image.resize((64, 64))  # must match training input size
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # add batch dimension

    # Prediction
    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction, axis=1)[0]

    # Show binary cancer prediction
    st.write("### 🧾 Prediction Result:")
    if binary_labels[class_idx] == "Cancerous":
        st.error("⚠️ This image shows signs of being **Cancerous**")
    else:
        st.success("✅ This image appears **Not Cancerous**")
