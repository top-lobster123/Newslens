"""NewsLens - News Article Classifier (Streamlit app).

Uses the trained scikit-learn Pipeline (TF-IDF -> Logistic Regression) from models/news_classifier.joblib.
No model is trained here; the app only loads the saved one and reads the evaluation reports.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "news_classifier.joblib"
INFO_PATH = BASE / "models" / "model_info.json"
REPORTS = BASE / "reports"
LOW_CONFIDENCE = 0.5

st.set_page_config(page_title="NewsLens", page_icon="📰", layout="centered")

SAMPLES = {
    "Business": "Shares of the retail giant surged 8% on Tuesday after quarterly earnings improved, lifting the stock market and boosting investor confidence in the economic outlook.",
    "Sports": "The team delivered a strong performance and secured the championship match with a late goal in front of a cheering home crowd.",
    "Politics": "Officials introduced a policy plan aimed at improving public services, while parliament debated the new government bill ahead of the election.",
    "Health": "Medical experts encouraged regular checkups, balanced diets and healthy routines to reduce the risk of common diseases.",
    "Technology": "A technology company introduced an artificial intelligence platform for business workflows and enterprise automation.",
    "Science": "Scientists reported findings that may improve understanding of climate patterns and environmental trends.",
    "Entertainment": "Critics praised the movie for its storytelling, performances and cinematography as the film opened in theatres.",
    "Education": "Educational institutions introduced new online courses to expand flexible learning for students.",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_info():
    return json.loads(INFO_PATH.read_text())


def classify(text):
    model = load_model()
    probs = model.predict_proba([text])[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda p: p[1], reverse=True)
    return [(str(c), float(p)) for c, p in ranked]


def page_classify():
    st.header("Classify a news article")
    st.write("Paste a news headline or article, or pick a sample, and the model will predict its category.")

    choice = st.selectbox("Sample articles (optional)", ["-- write my own --"] + list(SAMPLES))
    st.caption("Note: the built-in samples resemble the training data, so they score high. Try your own text too.")
    default = SAMPLES.get(choice, "")
    text = st.text_area("News text", value=default, height=160, key=f"text_{choice}")

    if st.button("Classify", type="primary"):
        if not text.strip():
            st.warning("Please enter some text first.")
            return
        ranked = classify(text)
        label, conf = ranked[0]
        st.subheader(f"Predicted category: {label}")
        st.metric("Confidence", f"{conf:.1%}")
        if conf < LOW_CONFIDENCE:
            st.warning(
                "Low confidence. The model recognised few words from this text, so this prediction "
                "may be unreliable. See the About page for why."
            )
        chart = pd.DataFrame(ranked, columns=["Category", "Probability"]).set_index("Category")
        st.bar_chart(chart)
        with st.expander("Top 3 categories"):
            for c, p in ranked[:3]:
                st.write(f"**{c}** — {p:.1%}")


def page_performance():
    st.header("Model performance")
    info = load_info()
    st.write(f"Selected model: **{info['model']}** (TF-IDF features + classifier, trained by the ML team).")

    st.subheader("Model comparison (test set)")
    comp = pd.read_csv(REPORTS / "model_comparison.csv")
    st.dataframe(comp.style.format({c: "{:.4f}" for c in comp.columns if c != "model"}), hide_index=True)

    st.subheader("Classification report (selected model)")
    st.code((REPORTS / "classification_report.txt").read_text(), language="text")

    st.subheader("Confusion matrix")
    st.image(str(REPORTS / "confusion_matrix.png"), width="stretch")

    st.info(
        "These scores come directly from the ML team's reports. Perfect scores (1.0) should be read with "
        "caution: the training dataset contains only 16 distinct texts, and every test text also appears in "
        "the training set. The scores show the model memorised the data, not how well it handles real news."
    )


def page_about():
    st.header("About NewsLens")
    info = load_info()
    st.write(
        "NewsLens is a college mini project that classifies news text into one of "
        f"{len(info['classes'])} categories: {', '.join(info['classes'])}."
    )
    st.markdown(
        "**Pipeline:** raw text → TF-IDF (unigrams + bigrams) → Logistic Regression → category and probabilities."
    )
    st.subheader("Known limitations")
    st.markdown(
        f"- The dataset has 30,000 rows but only **16 distinct texts** (template-style data).\n"
        f"- The TF-IDF vocabulary has only **{info['tfidf_vocabulary_size']} terms**, so many ordinary news "
        "articles contain few or no known words and receive low-confidence predictions.\n"
        "- Retraining on a larger real news dataset would fix this; the app would not need to change."
    )


st.sidebar.title("📰 NewsLens")
page = st.sidebar.radio("Navigate", ["Classify", "Model Performance", "About"])
{"Classify": page_classify, "Model Performance": page_performance, "About": page_about}[page]()
