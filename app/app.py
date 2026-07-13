"""
app.py
------
Streamlit web app for the Job Placement Prediction project.

Loads the saved scikit-learn Pipeline (preprocessing + best model) and
lets a user enter a student's academic profile to get an instant
Placed / Not Placed prediction with a confidence score.

Run with:
    streamlit run app/app.py
"""

import os
import sys
import json
import time
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import pandas as pd
import streamlit as st

from src import config

st.set_page_config(
    page_title="Student Job Placement Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------
# Custom styling (CSS injected once). Streamlit doesn't expose deep
# style control through its Python API, so a small CSS block is the
# standard way to get a more polished, "designed" look and feel.
# ---------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

/* ---- Warm cream & gold palette ----
   #FBFBF5  off-white background
   #FEED9F  soft light yellow
   #F7D327  bright gold accent
   #D0A823  deep mustard accent
   #504C41  warm charcoal / text
*/

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* Page background: soft cream gradient */
.stApp {
    background: linear-gradient(160deg, #FBFBF5 0%, #FEED9F 55%, #FBFBF5 100%);
    background-size: 200% 200%;
    animation: gradientShift 22s ease infinite;
}

@keyframes gradientShift {
    0%   { background-position: 0% 0%; }
    50%  { background-position: 100% 100%; }
    100% { background-position: 0% 0%; }
}

/* Fade-slide entrance for the whole main block */
.main .block-container {
    animation: fadeSlideIn 0.6s ease-out;
    max-width: 1100px;
}

@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* Hero header card */
.hero-card {
    background: #FFFFFF;
    border: 1px solid #F0E4B8;
    border-radius: 20px;
    padding: 2.2rem 2.5rem;
    margin-bottom: 1.8rem;
    box-shadow: 0 8px 28px rgba(208, 168, 35, 0.18);
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.5rem;
    font-weight: 700;
    color: #504C41;
    margin-bottom: 0.5rem;
}

.hero-subtitle {
    color: #6b6656;
    font-size: 1.05rem;
    line-height: 1.6;
}

.hero-subtitle b { color: #D0A823; }
.hero-subtitle i { color: #504C41; }

/* Section / form card */
.form-card {
    background: #FFFFFF;
    border: 1px solid #F0E4B8;
    border-radius: 18px;
    padding: 1.8rem 2rem 0.6rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 6px 20px rgba(208, 168, 35, 0.12);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}

.form-card:hover {
    box-shadow: 0 10px 28px rgba(208, 168, 35, 0.2);
}

.section-heading {
    color: #504C41;
    font-weight: 600;
    font-size: 1.3rem;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* Streamlit widget label color fix on light background */
label, .stMarkdown p, .stSelectbox label, .stSlider label {
    color: #504C41 !important;
}

/* Inputs */
div[data-baseweb="select"] > div {
    background-color: #FBFBF5 !important;
    border-radius: 10px !important;
    border: 1px solid #F0E4B8 !important;
}

.stSlider > div > div > div > div {
    background: linear-gradient(90deg, #F7D327, #D0A823) !important;
}

/* Predict button */
div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #F7D327, #D0A823);
    color: #504C41;
    font-weight: 700;
    font-size: 1.05rem;
    padding: 0.75rem 1rem;
    border: none;
    border-radius: 12px;
    box-shadow: 0 4px 16px rgba(208, 168, 35, 0.4);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

div.stButton > button:hover {
    transform: translateY(-2px) scale(1.01);
    box-shadow: 0 8px 24px rgba(208, 168, 35, 0.55);
    color: #504C41;
}

div.stButton > button:active {
    transform: translateY(0px) scale(0.99);
}

/* Result cards */
.result-card {
    border-radius: 18px;
    padding: 1.6rem 2rem;
    margin-top: 1.2rem;
    animation: popIn 0.45s cubic-bezier(0.34, 1.56, 0.64, 1);
    box-shadow: 0 8px 24px rgba(80, 76, 65, 0.15);
}

@keyframes popIn {
    0%   { opacity: 0; transform: scale(0.9) translateY(8px); }
    100% { opacity: 1; transform: scale(1) translateY(0); }
}

.result-placed {
    background: linear-gradient(135deg, #FEED9F, #FBFBF5);
    border: 1px solid #D0A823;
}

.result-not-placed {
    background: linear-gradient(135deg, #F3EFE4, #FBFBF5);
    border: 1px solid #504C41;
}

.result-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: #504C41;
    margin-bottom: 0.3rem;
}

.result-card div {
    color: #504C41;
}

.result-caption {
    color: #7a7461;
    font-size: 0.9rem;
    margin-top: 0.6rem;
}

/* Confidence bar */
.confidence-track {
    width: 100%;
    height: 10px;
    background: #F0E4B8;
    border-radius: 6px;
    overflow: hidden;
    margin-top: 0.6rem;
}

.confidence-fill {
    height: 100%;
    border-radius: 6px;
    animation: growBar 0.8s ease-out;
}

@keyframes growBar {
    from { width: 0%; }
}

footer {visibility: hidden;}

/* Custom copyright footer */
.custom-footer {
    text-align: center;
    color: #8a8471;
    font-size: 0.85rem;
    margin-top: 2.5rem;
    padding: 1.2rem 0 0.5rem 0;
    border-top: 1px solid #F0E4B8;
}

.custom-footer a {
    color: #D0A823;
    text-decoration: none;
    font-weight: 600;
}

.custom-footer a:hover {
    text-decoration: underline;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model_pipeline():
    """
    Loads the trained pipeline once and caches it across reruns,
    so we don't reload the model from disk on every user interaction.
    """
    if not os.path.exists(config.MODEL_PATH):
        return None
    return joblib.load(config.MODEL_PATH)


@st.cache_data
def load_model_metadata():
    if not os.path.exists(config.MODEL_METADATA_PATH):
        return None
    with open(config.MODEL_METADATA_PATH) as f:
        return json.load(f)


def render_hero():
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🎓 Student Job Placement Predictor</div>
            <div class="hero-subtitle">
                Fill in a student's academic profile below to predict whether
                they are likely to be <b>Placed</b> or <b>Not Placed</b>,
                based on a model trained on the real Kaggle
                <i>Campus Recruitment</i> dataset.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    current_year = datetime.now().year
    st.markdown(
        f"""
        <div class="custom-footer">
            © {current_year} Gokul M. All rights reserved. ·
            Built with Streamlit &amp; scikit-learn ·
            <a href="https://github.com/Gokulm29" target="_blank">GitHub</a> ·
            <a href="https://www.linkedin.com/in/gokul-m-0505a4279" target="_blank">LinkedIn</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    render_hero()

    pipeline = load_model_pipeline()
    metadata = load_model_metadata()

    if pipeline is None:
        st.error(
            "No trained model found yet.\n\n"
            "Please run the training pipeline first:\n\n"
            "```\npython -m src.train_model\n```"
        )
        st.stop()

    if metadata:
        with st.expander("ℹ️ About the model powering this app"):
            st.write(f"**Best model selected:** {metadata['best_model']}")
            st.json(metadata["metrics"])

    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">📋 Student Profile</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["M", "F"])
        ssc_p = st.slider("10th Grade (SSC) Percentage", 40.0, 100.0, 70.0)
        ssc_b = st.selectbox("10th Grade Board", ["Central", "Others"])
        hsc_p = st.slider("12th Grade (HSC) Percentage", 40.0, 100.0, 70.0)
        hsc_b = st.selectbox("12th Grade Board", ["Central", "Others"])
        hsc_s = st.selectbox("12th Grade Specialization", ["Commerce", "Science", "Arts"])
        degree_p = st.slider("Undergraduate Degree Percentage", 40.0, 100.0, 65.0)

    with col2:
        degree_t = st.selectbox("Undergraduate Degree Type", ["Sci&Tech", "Comm&Mgmt", "Others"])
        workex = st.selectbox("Prior Work Experience", ["Yes", "No"])
        etest_p = st.slider("Employability Test Percentage", 40.0, 100.0, 70.0)
        specialisation = st.selectbox("MBA Specialization", ["Mkt&HR", "Mkt&Fin"])
        mba_p = st.slider("MBA Percentage", 40.0, 100.0, 65.0)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("🔮 Predict Placement", type="primary")
    st.markdown('</div>', unsafe_allow_html=True)

    if predict_clicked:
        input_df = pd.DataFrame([{
            "gender": gender,
            "ssc_p": ssc_p,
            "ssc_b": ssc_b,
            "hsc_p": hsc_p,
            "hsc_b": hsc_b,
            "hsc_s": hsc_s,
            "degree_p": degree_p,
            "degree_t": degree_t,
            "workex": workex,
            "etest_p": etest_p,
            "specialisation": specialisation,
            "mba_p": mba_p,
        }])

        with st.spinner("Running the model..."):
            time.sleep(0.4)  # brief pause so the animation is perceptible
            prediction = pipeline.predict(input_df)[0]
            probabilities = pipeline.predict_proba(input_df)[0]
            confidence = probabilities[prediction]

        if prediction == 1:
            st.markdown(
                f"""
                <div class="result-card result-placed">
                    <div class="result-title">✅ Prediction: Placed</div>
                    <div>Confidence: {confidence:.1%}</div>
                    <div class="confidence-track">
                        <div class="confidence-fill" style="width:{confidence*100:.0f}%; background: linear-gradient(90deg, #F7D327, #D0A823);"></div>
                    </div>
                    <div class="result-caption">
                        This prediction is based on historical patterns in the training
                        data and is intended as an educational demo, not a guarantee
                        of real-world outcomes.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.balloons()
        else:
            st.markdown(
                f"""
                <div class="result-card result-not-placed">
                    <div class="result-title">⚠️ Prediction: Not Placed</div>
                    <div>Confidence: {confidence:.1%}</div>
                    <div class="confidence-track">
                        <div class="confidence-fill" style="width:{confidence*100:.0f}%; background: linear-gradient(90deg, #504C41, #7a7461);"></div>
                    </div>
                    <div class="result-caption">
                        This prediction is based on historical patterns in the training
                        data and is intended as an educational demo, not a guarantee
                        of real-world outcomes.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_footer()


if __name__ == "__main__":
    main()