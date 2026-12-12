import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Mental Health in Tech", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("outputs/cleaned.csv")


@st.cache_data
def load_metrics():
    with open("outputs/metrics.json") as f:
        return json.load(f)


@st.cache_data
def load_importance():
    return pd.read_csv("outputs/feature_importance.csv")


df = load_data()

page = st.sidebar.radio(
    "Go to",
    ["Overview", "Data Explorer", "Analysis", "Model Performance", "Predict"],
)

if page == "Overview":
    st.title("Mental Health in Tech: Treatment-Seeking Prediction")
    st.write(
        "This app explores the OSMI Mental Health in Tech Survey 2016 and predicts "
        "whether a respondent has sought treatment from a mental health professional."
    )
    st.warning("For exploration and education only. This is not a clinical or diagnostic tool.")
    c1, c2 = st.columns(2)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    st.download_button(
        "Download cleaned data (CSV)",
        df.to_csv(index=False),
        "cleaned_data.csv",
        "text/csv",
    )

elif page == "Data Explorer":
    st.title("Data Explorer")
    st.dataframe(df.head(50))

elif page == "Analysis":
    st.title("Analysis")
    st.write("Coming next.")

elif page == "Model Performance":
    st.title("Model Performance")
    m = load_metrics()
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{m['accuracy']:.1%}")
    c2.metric("F1-score", f"{m['f1_score']:.3f}")

elif page == "Predict":
    st.title("Predict")
    st.write("Coming next.")