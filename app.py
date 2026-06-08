import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from datetime import datetime
import cv2
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av

# ==========================
# TIME RESTRICTION
# 6 PM TO 10 PM
# ==========================

current_hour = datetime.now().hour

if current_hour < 18 or current_hour >= 22:
    st.error("System available only from 6 PM to 10 PM")
    st.stop()

# ==========================
# LOAD MODEL
# ==========================

model = tf.keras.models.load_model("model/sign_model.h5")

# ==========================
# CLASS NAMES
# ==========================

classes = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z','del','nothing','space'
]

# ==========================
# PAGE TITLE
# ==========================

st.title("Sign Language Detection System")

mode = st.sidebar.selectbox(
    "Choose Mode",
    ["Upload Image", "Real-Time Webcam"]
)

# ==========================
# IMAGE UPLOAD MODE
# ==========================

if mode == "Upload Image":

    uploaded_file = st.file_uploader(
        "Upload Sign Language Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Image"
        )

        image = image.resize((64, 64))

        img_array = np.array(image)

        img_array = img_array / 255.0

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        prediction = model.predict(
            img_array,
            verbose=0
        )

        confidence = np.max(
            prediction
        )

        class_index = np.argmax(
            prediction
        )

        st.success(
            f"Predicted Sign: {classes[class_index]}"
        )

        st.write(
            f"Confidence: {confidence:.2%}"
        )

# ==========================
# REAL-TIME WEBCAM MODE
# ==========================

elif mode == "Real-Time Webcam":

    st.subheader(
        "Real-Time Sign Language Detection"
    )

    class SignProcessor(VideoProcessorBase):

        def recv(self, frame):

            img = frame.to_ndarray(
                format="bgr24"
            )

            roi = cv2.resize(
                img,
                (64, 64)
            )

            roi = roi / 255.0

            roi = np.expand_dims(
                roi,
                axis=0
            )

            prediction = model.predict(
                roi,
                verbose=0
            )

            confidence = np.max(
                prediction
            )

            class_index = np.argmax(
                prediction
            )

            if confidence > 0.80:

                label = classes[
                    class_index
                ]

            else:

                label = "Unknown"

            cv2.putText(
                img,
                f"{label} ({confidence:.2f})",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            return av.VideoFrame.from_ndarray(
                img,
                format="bgr24"
            )

    webrtc_streamer(
        key="sign-detection",
        video_processor_factory=SignProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        }
    )