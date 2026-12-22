"""Streamlit demo:  streamlit run app.py"""
import json
import tempfile
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
import streamlit as st

from echoef.data import read_video
from echoef.predict import Predictor, Segmenter
from echoef.synthetic import make_video

HERE = Path(__file__).parent
REAL = [HERE / "runs/video/best.pt", HERE / "runs/seg/best.pt", HERE / "results/calibration.json"]
DEMO = [HERE / "demo/video.pt", HERE / "demo/seg.pt", HERE / "demo/calibration.json"]


@st.cache_resource
def load_models(paths):
    model, seg, calibration = paths
    return Predictor(model), Segmenter(seg), json.loads(Path(calibration).read_text())


def is_real(paths):
    """Tiny models are only ever trained on synthetic data, so they stay in demo mode."""
    if not all(p.exists() for p in paths):
        return False
    return not Predictor(paths[0], "cpu").ck["name"].startswith("tiny")


def overlay(video, masks, scale=4):
    """Draw the outline on an enlarged video and return MP4 bytes."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "overlay.mp4"
        with imageio.get_writer(path, fps=30, codec="libx264", macro_block_size=16) as writer:
            for frame, mask in zip(video, masks):
                big = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                rgb = cv2.cvtColor(big, cv2.COLOR_GRAY2RGB)
                mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                outline, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(rgb, outline, -1, (255, 176, 32), 2, cv2.LINE_AA)
                writer.append_data(rgb)
        return path.read_bytes()


def get_upload():
    st.write("Expects an apical four-chamber view.")
    file = st.file_uploader("Echo video", type=["avi", "mp4"])
    if file is None:
        return None
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{Path(file.name).suffix}"
        path.write_bytes(file.getvalue())
        try:
            return read_video(path)
        except ValueError:
            st.error("That file could not be read as a video.")
            return None


def show(video, models, true_ef=None):
    predictor, segmenter, calibration = models
    with st.spinner("Reading the video"):
        ef, sigma = predictor(video)
        masks = segmenter(video)
        clip = overlay(video, masks)
    half = calibration["sigma_factor"] * sigma
    low, high = max(ef - half, 0), min(ef + half, 100)

    left, right = st.columns([1, 1], gap="large")
    left.video(clip, format="video/mp4", loop=True, autoplay=True, muted=True)
    left.caption("Orange line: the left ventricle as outlined by the model.")
    with right:
        cols = st.columns(2)
        cols[0].metric("Estimated EF", f"{ef:.0f}%")
        if true_ef is None:
            cols[1].metric("90% interval", f"{low:.0f}–{high:.0f}%")
        else:
            cols[1].metric("True EF", f"{true_ef:.0f}%")
            st.write(f"90% interval: {low:.0f}% to {high:.0f}%")
        if sigma > calibration["refer_sigma"]:
            st.warning("Low confidence. A doctor should review this scan.")
        elif low < 50 < high:
            st.info("The interval crosses 50%, so this can't separate normal from reduced.")
        else:
            st.success("The model's uncertainty is in its usual range.")
        area = pd.DataFrame({"Frame": np.arange(len(masks)), "Area (pixels)": masks.sum((1, 2))})
        st.line_chart(area, x="Frame", y="Area (pixels)", height=220)


def main():
    st.set_page_config(page_title="Ejection fraction from echo video", layout="wide")
    st.title("Ejection fraction from echo video")
    st.write("Ejection fraction (EF) is the share of blood the left ventricle pumps out with each beat. "
             "This model estimates it from motion and says how sure it is.")
    st.caption("Research prototype. Not a medical device; do not use it for patient care.")
    if is_real(REAL):
        video = get_upload()
        if video is not None:
            show(video, load_models(tuple(map(str, REAL))))
        return
    st.info("Demo mode: this model was trained on synthetic drawings, not patient scans. "
            "Set the true EF, and see how close the estimate gets.")
    a, b = st.columns(2)
    true_ef = a.slider("True EF of the drawn heart (%)", 15, 75, 35)
    seed = b.number_input("Heart number (changes size, rate and noise)", 0, 9999, 1)
    video, _ = make_video(true_ef, np.random.default_rng(int(seed) + 10_000))
    show(video, load_models(tuple(map(str, DEMO))), true_ef)


main()
