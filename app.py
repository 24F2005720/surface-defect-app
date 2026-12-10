import os
import streamlit as st
try:
    os.environ.setdefault("HF_WEIGHTS_REPO", st.secrets["HF_WEIGHTS_REPO"])
except Exception:
    pass
import numpy as np
import streamlit as st
from PIL import Image

import infer

st.set_page_config(page_title="Surface Defect Segmentation", layout="wide")
st.title("Surface defect segmentation")
st.write(
    "Upload a grayscale surface image (the model was trained on 128 x 800). "
    "It marks four defect types: defect_a to defect_d."
)

COLORS = [(255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 200, 0)]


@st.cache_resource
def get_model():
    return infer.load_model()


def to_gray_128x800(img):
    gray = img.convert("L")
    if gray.size != (infer.WIDTH, infer.HEIGHT):
        gray = gray.resize((infer.WIDTH, infer.HEIGHT), Image.BILINEAR)
    return np.array(gray)


def overlay(gray, masks):
    rgb = np.stack([gray] * 3, axis=-1).astype(np.float32)
    for k in range(4):
        if masks[k].any():
            color = np.array(COLORS[k], dtype=np.float32)
            rgb[masks[k]] = 0.5 * rgb[masks[k]] + 0.5 * color
    return rgb.astype(np.uint8)


uploaded = st.file_uploader("Image", type=["png", "jpg", "jpeg", "bmp"])
use_flips = st.checkbox("Use flip averaging (slower, a bit more accurate)", value=True)

if uploaded is not None:
    image = Image.open(uploaded)
    gray = to_gray_128x800(image)
    if image.size != (infer.WIDTH, infer.HEIGHT):
        st.info("Image was resized to 800 x 128 to match the training data.")
    with st.spinner("Loading model and predicting..."):
        net, setting = get_model()
        masks, seg_probs, img_probs, kept = infer.predict(net, setting, gray, use_flips)

    left, right = st.columns(2)
    left.image(gray, caption="Input (grayscale)", use_container_width=True)
    right.image(overlay(gray, masks), caption="Predicted defects", use_container_width=True)

    st.subheader("Result per defect type")
    for k in range(4):
        pixels = int(masks[k].sum())
        status = "DETECTED" if kept[k] else "not detected"
        r, g, b = COLORS[k]
        st.markdown(
            f"**{infer.CLASS_NAMES[k]}** - {status} "
            f"(image-level probability {img_probs[k]:.2f}, {pixels} pixels) "
            f"<span style='color:rgb({r},{g},{b})'>&#9632;</span>",
            unsafe_allow_html=True,
        )
