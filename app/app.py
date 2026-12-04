"""
app.py
------
Streamlit web app for the Job Placement Prediction project.

Pages:
    Home        - what the project is, how it helps, how it works
    Prediction  - enter a student profile and get Placed / Not Placed

Run with:
    streamlit run app/app.py
"""

import os
import sys
import json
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

# Palette: indigo #4F46E5, navy #1E1B4B, teal #0D9488, coral #F9735B
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp button p { font-family: 'Poppins', sans-serif; }
.stApp { background: linear-gradient(180deg, #EEF0FF 0%, #F7F8FF 45%, #ECFDF9 100%); }
.block-container, [data-testid="stMainBlockContainer"] { max-width: 100% !important; padding: 4rem 4% 2rem !important; }
.hero { background: linear-gradient(120deg, #1E1B4B 0%, #4F46E5 60%, #0D9488 100%); border-radius: 24px; padding: 3rem; margin: 1rem 0 1.5rem; box-shadow: 0 14px 34px rgba(79,70,229,.28); animation: rise .6s ease-out; }
.hero h1 { color: #FFFFFF; font-size: 2.5rem; margin: 0 0 .6rem; padding: 0; }
.hero p { color: #E0E7FF; font-size: 1.05rem; line-height: 1.7; margin: 0; }
.section { color: #1E1B4B; font-size: 1.5rem; font-weight: 700; margin: 1.8rem 0 1rem; }
.card { background: #FFFFFF; border-radius: 18px; padding: 1.5rem; height: 240px; box-sizing: border-box; overflow: auto; border-top: 5px solid #4F46E5; box-shadow: 0 6px 18px rgba(30,27,75,.08); margin-bottom: 1rem; transition: transform .2s ease; }
.card:hover { transform: translateY(-5px); }
.card.teal { border-top-color: #0D9488; }
.card.coral { border-top-color: #F9735B; }
.card .icon { font-size: 2rem; }
.card h4 { color: #1E1B4B; margin: .4rem 0; padding: 0; }
.card p { color: #4B5563; font-size: .93rem; line-height: 1.6; margin: 0; }
.result { border-radius: 20px; padding: 1.8rem 2rem; margin: 1.2rem 0; animation: rise .5s ease-out; color: #FFFFFF; }
.result.yes { background: linear-gradient(120deg, #0F766E, #0D9488); }
.result.no { background: linear-gradient(120deg, #C2410C, #EA580C); }
.result .title { font-size: 1.7rem; font-weight: 700; }
.track { height: 10px; background: rgba(255,255,255,.3); border-radius: 8px; margin-top: .8rem; overflow: hidden; }
.fill { height: 100%; background: #FFFFFF; border-radius: 8px; }
.foot { text-align: center; color: #6B7280; font-size: .85rem; margin-top: 2.5rem; padding-top: 1.2rem; border-top: 1px solid #C7D2FE; }
.foot a { color: #4F46E5; font-weight: 600; text-decoration: none; }
div.stButton > button { width: 100%; border-radius: 12px; font-weight: 600; padding: .65rem 1rem; }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }
</style>
"""


@st.cache_resource
def load_model_pipeline():
    """Load the trained pipeline once and cache it across reruns."""
    if not os.path.exists(config.MODEL_PATH):
        return None
    return joblib.load(config.MODEL_PATH)


@st.cache_data
def load_model_metadata():
    if not os.path.exists(config.MODEL_METADATA_PATH):
        return None
    with open(config.MODEL_METADATA_PATH) as f:
        return json.load(f)


def go_to(page):
    st.session_state.page = page


def html(content):
    st.markdown(content, unsafe_allow_html=True)


def card(icon, title, text, color=""):
    html(f'<div class="card {color}"><div class="icon">{icon}</div><h4>{title}</h4><p>{text}</p></div>')


def card_row(items):
    for col, item in zip(st.columns(len(items)), items):
        with col:
            card(*item)


def render_nav():
    _, home_col, predict_col = st.columns([6, 1, 1])
    for col, label, page in [(home_col, "🏠 Home", "Home"), (predict_col, "🔮 Prediction", "Prediction")]:
        col.button(
            label,
            key=f"nav_{page}",
            width="stretch",
            type="primary" if st.session_state.page == page else "secondary",
            on_click=go_to,
            args=(page,),
        )


def render_home():
    html(
        '<div class="hero"><h1>🎓 Student Job Placement Predictor</h1>'
        "<p>A machine learning web app that estimates whether a student is likely to be "
        "placed, based on their academic marks, specialization and work experience.</p></div>"
    )

    html('<div class="section">📌 What is this project?</div>')
    st.write(
        "This project predicts whether a student will be **Placed** or **Not Placed** "
        "from their academic record, work experience and test scores. It covers the "
        "full workflow: data cleaning, model training and comparison, a Streamlit app "
        "and Docker containerization."
    )

    html('<div class="section">🗂️ The data</div>')
    st.write(
        "It uses the Kaggle **Campus Recruitment** dataset with **215 student records**. "
        "The model reads **12 inputs**: 5 scores and 7 categories."
    )
    card_row([
        ("📈", "Scores", "10th, 12th, degree, employability test and MBA percentages."),
        ("🏷️", "Categories", "Gender, 10th and 12th boards, 12th stream, degree type, work experience and MBA specialization.", "teal"),
        ("🚫", "Salary Excluded", "Salary is known only after placement, so using it would leak the answer to the model.", "coral"),
    ])

    html('<div class="section">⚙️ How it works</div>')
    card_row([
        ("🧹", "1. Clean", "Remove the row number, duplicate rows and the salary column."),
        ("🔧", "2. Preprocess", "Fill missing values, scale the scores and one-hot encode the categories.", "teal"),
        ("🧠", "3. Train", "Compare three models with 5-fold cross-validation on 80% of the data; keep 20% for testing.", "coral"),
        ("🏆", "4. Select", "Save the model with the best cross-validation F1-score."),
    ])

    html('<div class="section">📊 Model comparison</div>')
    st.table(pd.DataFrame({
        "Model": ["Logistic Regression ✅", "Random Forest", "Decision Tree"],
        "CV F1 (mean ± std)": ["89.3% ± 3.9", "87.3% ± 5.5", "84.6% ± 6.9"],
        "Test Accuracy": ["86.0%", "86.0%", "74.4%"],
        "Test Precision": ["92.9%", "87.5%", "77.1%"],
        "Test Recall": ["86.7%", "93.3%", "90.0%"],
        "Test F1": ["89.7%", "90.3%", "83.1%"],
        "Test ROC-AUC": ["93.8%", "93.1%", "61.3%"],
    }).set_index("Model"))
    st.write(
        "**Logistic Regression** was selected because it had the highest average F1-score "
        "in 5-fold cross-validation on the training data. The test set (43 students) was "
        "used only for the final check."
    )

    html('<div class="section">🤝 How does this project help?</div>')
    card_row([
        ("🧑‍🎓", "Students", "See how the model rates your profile and try different scores."),
        ("🏫", "Placement Cells", "Use it as one signal for who may need more training or mentoring.", "teal"),
        ("📚", "Learners", "Study a complete ML workflow, from raw data to a working web app.", "coral"),
    ])

    st.info("This is an educational demo. A prediction is not a guarantee of any real-world outcome.")
    _, middle, _ = st.columns([1, 1, 1])
    middle.button("🚀 Try a Prediction", type="primary", on_click=go_to, args=("Prediction",))


def render_prediction():
    html(
        '<div class="hero"><h1>🔮 Placement Prediction</h1>'
        "<p>Enter the student's details below and click Predict.</p></div>"
    )

    pipeline = load_model_pipeline()
    metadata = load_model_metadata()

    if pipeline is None:
        st.error(
            "No trained model found yet.\n\n"
            "Please run the training pipeline first:\n\n"
            "```\npython -m src.train_model\n```"
        )
        return

    with st.form("profile_form"):
        school, college, career = st.columns(3)

        with school:
            st.subheader("🏫 School")
            gender = st.selectbox("Gender", ["M", "F"])
            ssc_p = st.slider("10th (SSC) Percentage", 40.0, 100.0, 70.0)
            ssc_b = st.selectbox("10th Board", ["Central", "Others"])
            hsc_p = st.slider("12th (HSC) Percentage", 40.0, 100.0, 70.0)
            hsc_b = st.selectbox("12th Board", ["Central", "Others"])
            hsc_s = st.selectbox("12th Specialization", ["Commerce", "Science", "Arts"])

        with college:
            st.subheader("🎓 College")
            degree_p = st.slider("UG Degree Percentage", 40.0, 100.0, 65.0)
            degree_t = st.selectbox("UG Degree Type", ["Sci&Tech", "Comm&Mgmt", "Others"])
            specialisation = st.selectbox("MBA Specialization", ["Mkt&HR", "Mkt&Fin"])
            mba_p = st.slider("MBA Percentage", 40.0, 100.0, 65.0)

        with career:
            st.subheader("💼 Career")
            workex = st.selectbox("Prior Work Experience", ["Yes", "No"])
            etest_p = st.slider("Employability Test Percentage", 40.0, 100.0, 70.0)

        submitted = st.form_submit_button("🔮 Predict Placement", type="primary", width="stretch")

    if submitted:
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
        render_result(pipeline, input_df)

    if metadata:
        with st.expander("ℹ️ About the model powering this app"):
            st.write(f"**Best model selected:** {metadata['best_model']}")
            st.json(metadata["metrics"])


def render_result(pipeline, input_df):
    with st.spinner("Running the model..."):
        prediction = pipeline.predict(input_df)[0]
        probabilities = pipeline.predict_proba(input_df)[0]

    # Match probabilities to labels through classes_ (1 = Placed)
    classes = list(pipeline.classes_)
    placed_prob = float(probabilities[classes.index(1)])
    placed = prediction == 1
    confidence = placed_prob if placed else 1 - placed_prob

    style = "yes" if placed else "no"
    title = "✅ Prediction: Placed" if placed else "⚠️ Prediction: Not Placed"
    html(
        f'<div class="result {style}"><div class="title">{title}</div>'
        f"<div>Confidence: {confidence:.1%}</div>"
        f'<div class="track"><div class="fill" style="width:{confidence * 100:.0f}%"></div></div></div>'
    )

    left, right = st.columns(2)
    left.metric("Probability of Placed", f"{placed_prob:.1%}")
    right.metric("Probability of Not Placed", f"{1 - placed_prob:.1%}")

    with st.expander("📋 Profile used for this prediction"):
        st.dataframe(input_df, hide_index=True, width="stretch")

    if placed:
        st.balloons()


def render_footer():
    html(
        f'<div class="foot">© {datetime.now().year} Gokul M. All rights reserved. · '
        "Built with Streamlit &amp; scikit-learn · "
        '<a href="https://github.com/Gokulm29" target="_blank">GitHub</a> · '
        '<a href="https://www.linkedin.com/in/gokul-m-0505a4279" target="_blank">LinkedIn</a></div>'
    )


def main():
    html(CUSTOM_CSS)
    st.session_state.setdefault("page", "Home")
    render_nav()

    if st.session_state.page == "Home":
        render_home()
    else:
        render_prediction()

    render_footer()


if __name__ == "__main__":
    main()