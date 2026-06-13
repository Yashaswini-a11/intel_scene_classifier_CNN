import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model

# Page Config
st.set_page_config(
    page_title="Intel Scene Classifier",
    page_icon="🖼️",
    layout="wide"
)

# Load Model
from tensorflow.keras.models import load_model

model = load_model(
    "saved_models/scene_classifier.keras"
)

model.save(
    "saved_models/scene_classifier_small.h5",
    include_optimizer=False
)


# Class Names
class_names = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

# Title
st.markdown(
    """
    <h1 style='text-align:center;'>
        🏞️ Intel Image Scene Classification
    </h1>
    """,
    unsafe_allow_html=True
)

st.write("Upload an image and let the CNN predict the scene category.")

uploaded_file = st.file_uploader(
    "Choose an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    # Preprocess
    img = image.resize((150, 150))

    img_array = np.array(img) / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    prediction = model.predict(
        img_array,
        verbose=0
    )

    predicted_index = np.argmax(prediction)

    predicted_class = class_names[predicted_index]

    confidence = np.max(prediction) * 100

    with col2:

        st.success(
            f"Prediction: {predicted_class.upper()}"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.subheader("Class Probabilities")

        for i, cls in enumerate(class_names):
            st.progress(float(prediction[0][i]))
            st.write(
                f"{cls}: {prediction[0][i]*100:.2f}%"
            )

        st.balloons()