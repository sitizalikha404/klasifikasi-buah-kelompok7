import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

st.set_page_config(
    page_title="Klasifikasi Boh Meulieng & Boh Pala - Kelompok 7",
    page_icon="🌿",
    layout="wide"
)

with st.sidebar:
    st.title("🌿 Kelompok 7")
    st.markdown("**Tugas Besar Pengolahan Citra**")
    st.divider()
    st.subheader("👨‍💻 Tim Developer")
    st.markdown("""
    * **Rahman Alfando**
    * **Muhammad Ihsan** (NPM: 23105111123)
    * **Ricad Rahnanda** (NPM: 22105111110)
    * **Muhammad Al Ghifari** (NPM: 23105111093)
    """)
    st.divider()
    st.info("Model CNN (MobileNetV2) untuk klasifikasi citra Boh Meulieng dan Boh Pala.")

st.title("Sistem Klasifikasi Citra Boh Meulieng & Boh Pala")
st.write("Unggah foto buah **Boh Meulieng** atau **Boh Pala** (JPG/PNG) untuk mendeteksi jenisnya.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('model_klasifikasi_buah.h5', compile=False)

model = load_model()
CLASS_NAMES = ['Boh Meulieng', 'Boh Pala']

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Unggah Gambar")
    uploaded_file = st.file_uploader("Pilih foto buah...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Foto yang diunggah", use_container_width=True)

with col2:
    st.subheader("2. Hasil Klasifikasi AI")
    if uploaded_file is not None:
        with st.spinner("Sedang menganalisis citra..."):
            image_resized = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
            img_array = np.asarray(image_resized, dtype=np.float32) / 255.0
            img_batch = np.expand_dims(img_array, axis=0)

            predictions = model.predict(img_batch)
            score = predictions[0]
            predicted_index = np.argmax(score)
            predicted_class = CLASS_NAMES[predicted_index]
            confidence = np.max(score) * 100

        st.success(f"### Hasil Prediksi: **{predicted_class}**")
        st.metric(label="Tingkat Keyakinan (Confidence)", value=f"{confidence:.2f}%")

        st.write("**Rincian Probabilitas:**")
        for i, class_name in enumerate(CLASS_NAMES):
            prob = float(score[i])
            st.write(f"- {class_name}: **{prob*100:.2f}%**")
            st.progress(prob)
    else:
        st.info("Silakan unggah gambar di sebelah kiri terlebih dahulu.")