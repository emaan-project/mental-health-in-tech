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

    target = "treatment"
    target_col = [c for c in df.columns if "treatment" in c.lower()]
    if target_col:
        target = target_col[0]

    filtered = df.copy()
    cat_cols = [c for c in df.columns if df[c].dtype == "object"]

    st.sidebar.subheader("Filters")
    filter_col = st.sidebar.selectbox("Filter by", ["None"] + cat_cols)
    if filter_col != "None":
        options = sorted(df[filter_col].dropna().astype(str).unique())
        chosen = st.sidebar.multiselect("Values", options, default=options)
        filtered = filtered[filtered[filter_col].astype(str).isin(chosen)]

    st.write(f"Showing {len(filtered)} of {len(df)} rows")
    st.dataframe(filtered.head(50))

    feature = st.selectbox("Choose a feature", [c for c in df.columns if c != target])
    chart_type = st.selectbox("Chart type", ["Bar", "Pie", "Histogram"])

    if chart_type == "Bar":
        if filtered[feature].dtype == "object" or filtered[feature].nunique() < 15:
            counts = (
                filtered.groupby(feature)[target]
                .apply(lambda s: (s.astype(str).isin(["1", "Yes", "yes", "True"])).mean())
                .reset_index(name="treatment_rate")
            )
            fig = px.bar(counts, x=feature, y="treatment_rate",
                         title=f"Treatment rate by {feature}")
        else:
            fig = px.histogram(filtered, x=feature, color=target,
                               title=f"{feature} by treatment")
    elif chart_type == "Pie":
        fig = px.pie(filtered, names=feature, title=f"Share of {feature}")
    else:
        fig = px.histogram(filtered, x=feature, color=target,
                           title=f"{feature} distribution")

    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download filtered data (CSV)",
        filtered.to_csv(index=False),
        "filtered_data.csv",
        "text/csv",
    )
elif page == "Analysis":
    st.title("Analysis")

    st.subheader("Descriptive statistics")
    desc = df.describe(include="all").T
    st.dataframe(desc.astype(str))
    st.download_button(
        "Download statistics (CSV)",
        desc.to_csv(),
        "descriptive_statistics.csv",
        "text/csv",
    )

    st.subheader("Correlation heatmap")
    num_df = df.select_dtypes(include="number")
    if num_df.shape[1] >= 2:
        corr = num_df.corr()
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("Not enough numeric columns for a correlation heatmap.")

    st.subheader("Outliers")
    num_cols = list(num_df.columns)
    if num_cols:
        default_idx = next(
            (i for i, c in enumerate(num_cols) if "age" in c.lower()), 0
        )
        col = st.selectbox("Choose a numeric column", num_cols, index=default_idx)
        fig_box = px.box(df, y=col, points="outliers", title=f"Boxplot of {col}")
        st.plotly_chart(fig_box, use_container_width=True)

        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        outliers = df[(df[col] < low) | (df[col] > high)]
        st.write(f"Outliers found by the IQR rule: {len(outliers)}")
        st.write(f"Normal range: {low:.1f} to {high:.1f}")
    else:
        st.info("No numeric columns found.")

elif page == "Model Performance":
    st.title("Model Performance")
    m = load_metrics()

    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{m['accuracy']:.1%}")
    c2.metric("F1-score", f"{m['f1_score']:.3f}")
    st.caption("Both are measured on a held-out test set the model never saw during training.")

    st.subheader("Confusion matrix")
    cm = m["confusion_matrix"]
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted No", "Predicted Yes"],
        y=["Actual No", "Actual Yes"],
        color_continuous_scale="Blues",
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    st.subheader("Feature importance")
    imp = load_importance()
    st.write("Columns in the file:", list(imp.columns))
    name_col = imp.columns[0]
    value_col = imp.columns[1]
    top_n = st.slider("How many features to show", 5, min(30, len(imp)), 10)
    top = imp.sort_values(value_col, ascending=False).head(top_n)
    fig_imp = px.bar(
        top.sort_values(value_col),
        x=value_col,
        y=name_col,
        orientation="h",
        title=f"Top {top_n} features",
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    st.download_button(
        "Download feature importance (CSV)",
        imp.to_csv(index=False),
        "feature_importance.csv",
        "text/csv",
    )

elif page == "Predict":
    st.title("Predict")
    st.write(
        "Answer the questions below to see whether the model predicts that a person "
        "has sought treatment. This is for exploration and education only, not a "
        "clinical or diagnostic tool."
    )

    @st.cache_resource
    def load_model():
        return joblib.load("outputs/model.joblib")

    model = load_model()
    features = list(model.feature_names_in_)

    key_words = [
        "what is your age",
        "what is your gender",
        "what country do you live in",
        "how many employees",
        "provide mental health benefits",
        "family history",
        "not being treated",
        "work remotely",
    ]
    key_cols = [c for c in features if any(k in c.lower() for k in key_words)]
    other_cols = [c for c in features if c not in key_cols]

    def make_widget(col, prefix):
        series = df[col].dropna()
        key = f"{prefix}_{col}"
        if pd.api.types.is_numeric_dtype(series):
            if pd.api.types.is_integer_dtype(series):
                return st.number_input(
                    col, min_value=int(series.min()), max_value=int(series.max()),
                    value=int(series.median()), step=1, key=key,
                )
            return st.number_input(
                col, min_value=float(series.min()), max_value=float(series.max()),
                value=float(series.median()), key=key,
            )
        options = sorted(series.astype(str).unique())
        common = str(series.mode().iloc[0])
        idx = options.index(common) if common in options else 0
        return st.selectbox(col, options, index=idx, key=key)

    with st.form("predict_form"):
        answers = {}
        st.subheader("Main questions")
        for col in key_cols:
            answers[col] = make_widget(col, "key")

        with st.expander("More questions (optional, defaults to the most common answer)"):
            for col in other_cols:
                answers[col] = make_widget(col, "other")

        submitted = st.form_submit_button("Predict")

    if submitted:
        try:
            row = pd.DataFrame([answers])[features]
            proba = model.predict_proba(row)[0]
            classes = list(model.classes_)
            if 1 in classes:
                pos = 1
            elif "Yes" in classes:
                pos = "Yes"
            else:
                pos = classes[-1]
            p_yes = float(proba[classes.index(pos)])
            label = "Yes" if p_yes >= 0.5 else "No"

            st.subheader("Result")
            if label == "Yes":
                st.success(f"Predicted: has sought treatment (Yes), probability {p_yes:.0%}")
            else:
                st.info(f"Predicted: has not sought treatment (No), probability of Yes is {p_yes:.0%}")
            st.progress(p_yes)
            st.caption("This is a statistical estimate from survey data, not medical advice.")
        except Exception as e:
            st.error(f"Sorry, the prediction failed: {e}")