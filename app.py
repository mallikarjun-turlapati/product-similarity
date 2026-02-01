import streamlit as st
import numpy as np
import pickle
from PIL import Image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
from sklearn.metrics.pairwise import cosine_similarity
import os
import base64

# ---------------------------------------------------
# Streamlit Page Setup
# ---------------------------------------------------
st.set_page_config(page_title="🛍️ Product Similarity Finder", layout="wide")
st.markdown(
    """
    <style>
        body {
            background-color: #0e1117;
            color: #fafafa;
        }
        .title {
            text-align: center;
            font-size: 38px;
            font-weight: 700;
            margin-bottom: 5px;
        }
        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #cccccc;
            margin-bottom: 25px;
        }
        .card {
            background-color: #1e1e1e;
            border-radius: 16px;
            box-shadow: 0px 0px 12px rgba(255,255,255,0.08);
            padding: 12px;
            text-align: center;
            transition: all 0.25s ease-in-out;
            height: 380px;
        }
        .card:hover {
            transform: scale(1.03);
            box-shadow: 0px 0px 18px rgba(255,255,255,0.2);
        }
        .card img {
            border-radius: 12px;
            width: 100%;
            max-height: 290px;
            object-fit: cover;
            background-color: #ffffff;
            cursor: pointer;
        }
        .metric {
            font-size: 16px;
            color: #9ad0ec;
            margin-top: 8px;
        }
        .stButton>button {
            background-color: #008CBA;
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            font-weight: 600;
            padding: 0.5em 1.2em;
            transition: all 0.3s ease;
        }
        .stButton>button:hover {
            background-color: #009fe3;
            transform: scale(1.05);
        }
        /* Modal styling */
        .modal {
            display: none;
            position: fixed;
            z-index: 10;
            left: 0;
            top: 0;
            width: 100%;
            height: 100%;
            overflow: auto;
            background-color: rgba(0,0,0,0.9);
        }
        .modal-content {
            margin: 5% auto;
            display: block;
            max-width: 90%;
            border-radius: 8px;
        }
        .close {
            position: absolute;
            top: 30px;
            right: 60px;
            color: white;
            font-size: 40px;
            font-weight: bold;
            cursor: pointer;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------
# Load Model and Features
# ---------------------------------------------------
@st.cache_resource
def load_model():
    base = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    return Model(inputs=base.input, outputs=base.output)

@st.cache_data
def load_features():
    feats = np.load("features.npy")
    files = pickle.load(open("filenames.pkl", "rb"))
    feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    return feats, files

model = load_model()
features, filenames = load_features()

# ---------------------------------------------------
# Extract Features
# ---------------------------------------------------
def extract_features(img: Image.Image):
    img = img.convert("RGB").resize((224, 224))
    img_array = image.img_to_array(img)
    expanded = np.expand_dims(img_array, axis=0)
    preprocessed = preprocess_input(expanded)
    result = model.predict(preprocessed, verbose=0).flatten()
    return result / np.linalg.norm(result)

# ---------------------------------------------------
# Recommend Function
# ---------------------------------------------------
def recommend(feature_vec, top_k=5):
    similarity = cosine_similarity([feature_vec], features)[0]
    indices = np.argsort(similarity)[::-1][:top_k]
    return [(filenames[i], similarity[i]) for i in indices]

# ---------------------------------------------------
# Helper: Encode image to base64 (for HD display)
# ---------------------------------------------------
def get_image_base64(path):
    with open(path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

# ---------------------------------------------------
# UI Layout
# ---------------------------------------------------
st.markdown('<div class="title">🛒 Product Similarity Finder</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload a product image and discover visually similar items instantly.</div>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 2.5], gap="large")

with col1:
    st.markdown("### 📤 Upload Product Image")
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    top_k = st.slider("🔢 Number of similar products", 3, 10, 5)
    submit = st.button("🚀 Find Similar Products")

with col2:
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="🖼️ Uploaded Image", use_container_width=False, width=300)

        if submit:
            with st.spinner("✨ Analyzing image... Please wait..."):
                feature = extract_features(img)
                results = recommend(feature, top_k=top_k)

            st.markdown("---")
            st.subheader("🎯 Top Similar Products")

            cols = st.columns(min(top_k, 5))
            for i, (path, sim) in enumerate(results):
                col = cols[i % 5]
                with col:
                    if os.path.exists(path):
                        b64 = get_image_base64(path)
                        html = f"""
                            <div class="card">
                                <img src="data:image/jpeg;base64,{b64}" alt="Similar Product"
                                    onclick="openModal('{b64}')">
                                <div class="metric"><b>Similarity:</b> {sim:.3f}</div>
                            </div>
                        """
                        st.markdown(html, unsafe_allow_html=True)
                    else:
                        st.warning(f"⚠️ Image not found: {path}")

            # Modal (for full-screen view)
            st.markdown("""
                <div id="myModal" class="modal">
                    <span class="close" onclick="closeModal()">&times;</span>
                    <img class="modal-content" id="modalImg">
                </div>
                <script>
                    function openModal(imgData) {
                        var modal = document.getElementById("myModal");
                        var modalImg = document.getElementById("modalImg");
                        modal.style.display = "block";
                        modalImg.src = "data:image/jpeg;base64," + imgData;
                    }
                    function closeModal() {
                        var modal = document.getElementById("myModal");
                        modal.style.display = "none";
                    }
                </script>
            """, unsafe_allow_html=True)

            st.success("✅ Results generated successfully!", icon="🔥")
        else:
            st.info("💡 Adjust the number of results and click **Find Similar Products** to start.")
    else:
        st.warning("📸 Please upload an image first.")
