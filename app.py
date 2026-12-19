"""Streamlit web app - paste a product review and see whether it looks genuine or fake.

Run it with:   streamlit run app.py
"""
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "models/fake_review_detector.joblib"
EXAMPLES_PATH = "predictions/test_predictions.csv"

st.set_page_config(page_title="Fake Review Detector", page_icon="🕵️")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_examples():
    """A few short test reviews that the model classified correctly (3 fake, 3 genuine)."""
    df = pd.read_csv(EXAMPLES_PATH)
    df = df[df["correct"] & (df["text_"].str.len() < 300)]
    return pd.concat([df[df["actual"] == "Fake (CG)"].sample(3, random_state=1),
                      df[df["actual"] == "Genuine (OR)"].sample(3, random_state=1)])


def clean_text(text):
    """Same cleaning as in the notebook: lower-case, letters only, stop-words kept."""
    return " ".join(re.sub(r"[^a-z\s]", " ", text.lower()).split())


def explain(model, cleaned):
    """Which words/phrases of this review pushed the decision, and in which direction."""
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = vec.transform([cleaned]).tocoo()
    names = vec.get_feature_names_out()
    effect = pd.DataFrame({"word / phrase": names[x.col], "effect": x.data * clf.coef_[0][x.col]})
    return effect.sort_values("effect", ascending=False)


model = load_model()
examples = load_examples()

st.title("🕵️ Fake Product Review Detector")
st.caption("AI Mini Project 2 (Project #15) - Linear SVM + TF-IDF, trained on 40,420 product reviews")

example_labels = [f"{r.actual}: {r.text_[:70]}..." for r in examples.itertuples()]
choice = st.selectbox("Try an example from the test set (optional)",
                      ["- write your own review below -"] + example_labels)
if st.button("Use this example") and choice in example_labels:
    st.session_state["review_text"] = examples.iloc[example_labels.index(choice)]["text_"]

review = st.text_area("Product review", key="review_text", height=160,
                      placeholder="Paste or type an English product review here...")

if st.button("Check review", type="primary"):
    cleaned = clean_text(review)
    if len(cleaned.split()) < 3:
        st.warning("Please enter a review with at least a few words.")
    else:
        score = float(model.decision_function([cleaned])[0])
        is_fake = score > 0
        strength = "borderline" if abs(score) < 0.3 else "fairly clear" if abs(score) < 1 else "very clear"

        if is_fake:
            st.error(f"**Looks FAKE** (computer-generated) - {strength} case")
        else:
            st.success(f"**Looks GENUINE** - {strength} case")
        st.metric("Model score (above 0 = fake, below 0 = genuine)", f"{score:+.2f}")

        with st.expander("Why did the model decide this?"):
            effect = explain(model, cleaned)
            col1, col2 = st.columns(2)
            col1.markdown("**Pushed towards FAKE**")
            col1.dataframe(effect.head(6).round(3), hide_index=True)
            col2.markdown("**Pushed towards GENUINE**")
            col2.dataframe(effect.tail(6).iloc[::-1].round(3), hide_index=True)

st.divider()
st.caption("Limitation: the model learned to spot computer-generated reviews of one specific dataset. "
           "It is a study project, not proof that a real review is fake.")
