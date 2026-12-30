"""Local casting inspection demo. Run with streamlit run app.py."""
import json
from pathlib import Path
from textwrap import dedent

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import tensorflow as tf

from casting_project import SIZE, gradcam, overlay
from input_guard import check_input, embedding_model, load_guard

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
st.set_page_config(page_title="Casting Inspection Studio", page_icon="🔍", layout="wide")

st.markdown("""
<style>
:root { --ink:#e7eaf0; --muted:#a0a8b5; --accent:#71c8b7; --line:#303640; }
.stApp { background:#101216; color:var(--ink); }
.stApp, .stApp p, .stApp label { font-family:'Segoe UI', sans-serif; }
[data-testid="stHeader"] { background:rgba(16,18,22,.96); }
[data-testid="stMainBlockContainer"] { max-width:1080px; padding-top:3.5rem; padding-bottom:3rem; }
.hero { border-bottom:1px solid var(--line); padding:8px 0 24px; margin-bottom:20px; }
.hero-copy { max-width:760px; }
.eyebrow { display:inline-flex; align-items:center; gap:8px; font-size:11px;
  font-weight:700; letter-spacing:1.8px; text-transform:uppercase; }
.hero .eyebrow { color:var(--accent); }
.hero h1 { font-family:'Segoe UI',sans-serif; font-size:clamp(30px,3.5vw,42px);
  letter-spacing:-1.5px; line-height:1.12; margin:9px 0 8px; color:var(--ink); font-weight:700; }
.hero p { color:var(--muted); font-size:16px; line-height:1.5; margin:0; }
.section-title { color:var(--ink); font-family:'Segoe UI',sans-serif;
  font-size:22px; font-weight:700; margin:0 0 5px; letter-spacing:-.6px; }
.section-note { color:var(--muted); font-size:14px; line-height:1.5; margin:0 0 14px; }
.step { color:var(--accent); font-size:11px; font-weight:700; letter-spacing:1.6px;
  text-transform:uppercase; margin-bottom:6px; }
[data-testid="stFileUploaderDropzone"] { border:1px dashed #48535e; border-radius:12px;
  background:#15181e; padding:20px 14px; }
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span { color:var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button { border-radius:8px; border:1px solid #46515d;
  color:var(--ink); background:#252b33; font-weight:600; }
[data-testid="stVerticalBlockBorderWrapper"] > div { border-color:var(--line); background:#191c22; }
.empty-panel { background:#191c22; border:1px solid var(--line); border-radius:14px;
  padding:25px; min-height:245px; }
.empty-icon { width:47px; height:47px; display:grid; place-items:center; border-radius:13px;
  background:#223631; color:var(--accent); font-size:24px; margin-bottom:14px; }
.guide-row { display:flex; gap:12px; align-items:flex-start; padding:10px 0;
  border-top:1px solid var(--line); color:var(--muted); font-size:14px; line-height:1.45; }
.guide-num { color:var(--accent); font-weight:700; min-width:22px; }
.result-banner { padding:18px 20px; border-radius:15px; margin:4px 0 12px;
  border:1px solid var(--result-border); background:var(--result-bg); color:var(--result-ink); }
.result-banner .eyebrow { font-size:10px; opacity:.85; }
.result-banner h2 { color:var(--result-ink); margin:5px 0 3px; font-size:28px;
  letter-spacing:-.7px; font-family:'Segoe UI',sans-serif; }
.result-banner p { color:var(--result-ink); font-size:14px; margin:0; }
.score-track { height:8px; border-radius:20px; background:#303640; overflow:hidden; margin:4px 0 6px; }
.score-fill { height:100%; border-radius:20px; background:var(--accent); }
[data-testid="stMetric"] { background:#191c22; border:1px solid var(--line); padding:12px 16px; border-radius:13px; }
[data-testid="stMetricValue"] { color:var(--ink); }
[data-testid="stImage"] img { border-radius:12px; }
.footer-note { border-top:1px solid var(--line); margin-top:12px; padding-top:15px;
  color:var(--muted); font-size:12px; }
@media(max-width:640px) {
  .hero-copy { max-width:100%; }
  [data-testid="stMainBlockContainer"] { padding-top:2rem; }
}
</style>
<div class="hero">
  <div class="hero-copy">
    <div class="eyebrow">● &nbsp; Inspection studio</div>
    <h1>Casting inspection</h1>
    <p>Screen pump impeller images and explore the model’s visual explanation.</p>
  </div>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    config = json.loads((ARTIFACTS / "selection.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(ARTIFACTS / "selected.keras", compile=False)
    guard = None
    if (ARTIFACTS / "guard.json").exists() and (ARTIFACTS / "guard_anchors.npz").exists():
        try:
            guard = load_guard(ARTIFACTS)
        except (ValueError, OSError, KeyError):
            pass
    return config, model, embedding_model(model), guard


if not (ARTIFACTS / "selection.json").exists() or not (ARTIFACTS / "selected.keras").exists():
    st.warning("Model files are missing. Train the project or copy the trained artifacts here first.")
    st.stop()

config, model, extractor, guard = load_artifacts()
upload_col, detail_col = st.columns([1, 1.25], gap="large")
with upload_col:
    with st.container(border=True):
        st.markdown(dedent("""
        <div class="step">01 &nbsp; Image input</div>
        <div class="section-title">Upload a casting photo</div>
        <div class="section-note">Choose one clear, front-facing image of the impeller.</div>
        """), unsafe_allow_html=True)
        upload = st.file_uploader("Casting image", type=["jpg", "jpeg", "png", "bmp"],
                                  label_visibility="collapsed")
        st.caption("JPG, PNG or BMP · One image at a time")

with detail_col:
    if upload is None:
        st.markdown(dedent("""
        <div class="empty-panel">
          <div class="empty-icon">◎</div>
          <div class="step">02 &nbsp; Inspection preview</div>
          <div class="section-title">Ready for an image</div>
          <div class="section-note">Your screening results will appear here after upload.</div>
          <div class="guide-row"><span class="guide-num">01</span><span>Use an evenly lit, sharp photo.</span></div>
          <div class="guide-row"><span class="guide-num">02</span><span>Keep the full impeller visible.</span></div>
          <div class="guide-row"><span class="guide-num">03</span><span>Review the score and heatmap with an inspector.</span></div>
        </div>
        """), unsafe_allow_html=True)
    else:
        try:
            with Image.open(upload) as im:
                image = ImageOps.exif_transpose(im).convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            st.error("This file could not be read as an image.")
            st.stop()
        array = np.asarray(image)
        with st.spinner("Analyzing casting image…"):
            score = float(model.predict(array[None].astype(np.float32), verbose=0)[0, 0])
            heat = gradcam(model, array, config["kind"])
            if guard is None:
                input_warnings = ["Input reference checks are unavailable."]
            else:
                guard_config, anchors = guard
                input_warnings, _ = check_input(array, extractor, guard_config, anchors)
        threshold = float(config["threshold"])
        uncertain = bool(input_warnings) or abs(score - threshold) <= float(config["review_margin"])
        result = "Human review" if uncertain else ("Defective" if score >= threshold else "OK")
        palette = {
            "OK": ("#182e26", "#315b45", "#91d9af", "Screening score is below the decision threshold."),
            "Defective": ("#342321", "#704039", "#ffb3a6", "Route this part to a qualified inspector."),
            "Human review": ("#342b1a", "#69532b", "#f2ce87",
                             "Possible defect or unfamiliar input. Route to an inspector." if input_warnings
                             else "The score is close to the threshold. Route to an inspector."),
        }
        bg, border, ink, message = palette[result]
        st.markdown(dedent(f"""
        <div class="result-banner" style="--result-bg:{bg};--result-border:{border};--result-ink:{ink}">
          <div class="eyebrow">Screening result</div>
          <h2>{result}</h2><p>{message}</p>
        </div>
        """), unsafe_allow_html=True)
        for warning in input_warnings:
            st.warning(warning + " An OK result has been withheld.")
        st.metric("Defect score", f"{score:.1%}")
        st.markdown(f'<div class="score-track"><div class="score-fill" style="width:{score * 100:.2f}%"></div></div>',
                    unsafe_allow_html=True)
        st.caption(f"Decision threshold {threshold:.1%} · Score may be uncalibrated.")
        original, explanation = st.tabs(["Model input", "Grad-CAM heatmap"])
        with original:
            st.image(image, caption="Image supplied to the model", use_container_width=True)
        with explanation:
            st.image(overlay(array, heat), caption="Sensitivity of the defect score", use_container_width=True)
            st.caption("Heatmaps indicate model sensitivity and do not reliably locate defects.")
            if input_warnings:
                st.warning("The heatmap may be unreliable for this unfamiliar input.")

st.markdown("""
<div class="footer-note">Research demo · Verify flagged and uncertain parts with a qualified inspector.</div>
""", unsafe_allow_html=True)
