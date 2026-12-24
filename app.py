import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(page_title="Klasifikasi Kopi Arabika", page_icon="☕")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model_kopi_arabika.keras")

model = load_model()

with open("class_names.json", "r") as f:
    class_names = json.load(f)

st.title("Klasifikasi Biji Kopi Arabika")
st.write("Aplikasi untuk mengidentifikasi biji kopi Arabika normal dan cacat menggunakan CNN.")

uploaded_file = st.file_uploader("Upload gambar biji kopi", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar yang diunggah", width="stretch")

    img = image.resize((224, 224))
    img_array = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

    prediction = model.predict(img_array)
    index = np.argmax(prediction)

    st.subheader("Hasil Klasifikasi")
    st.success(class_names[index])

    for i, name in enumerate(class_names):
        st.write(f"{name}: {prediction[0][i]*100:.2f}%")
