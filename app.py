import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Mobile Price Range Predictor", page_icon="📱", layout="wide")

CSV_NAME = "Mobile_Price_Range_100_Records.csv"
TARGET = "Price_Range"
CLASS_NAMES = ["Low", "Medium", "High", "Very High"]
CATEGORY_MAP = {0: "Low", 1: "Medium", 2: "High", 3: "Very High"}


# ---------------------------------------------------------------- data
@st.cache_data
def load_data(path):
    return pd.read_csv(path)


def get_dataframe():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, CSV_NAME)
    if os.path.exists(path):
        return load_data(path)

    st.warning(
        f"`{CSV_NAME}` was not found in the repo. "
        "Upload it below (or add it to your GitHub repo next to app.py)."
    )
    uploaded = st.file_uploader("Upload the mobile price CSV", type="csv")
    if uploaded is None:
        st.stop()
    return pd.read_csv(uploaded)


# --------------------------------------------------------------- model
@st.cache_resource
def train_model(df):
    X = df.drop(TARGET, axis=1)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1-score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3])
    return model, metrics, cm, X_train.shape, X_test.shape


# ------------------------------------------------------------------ UI
st.title("📱 Mobile Price Range Prediction")
st.caption("Random Forest classifier: predicts Low / Medium / High / Very High from phone specs.")

df = get_dataframe()

if TARGET not in df.columns:
    st.error(f"Column `{TARGET}` not found. Columns available: {list(df.columns)}")
    st.stop()

model, metrics, cm, train_shape, test_shape = train_model(df)
X = df.drop(TARGET, axis=1)

tab_data, tab_eval, tab_feat, tab_pred = st.tabs(
    ["📊 Dataset", "✅ Model Evaluation", "⭐ Feature Importance", "🔮 Predict"]
)

# ------------------------------------------------------------- dataset
with tab_data:
    st.subheader("Dataset preview")
    st.dataframe(df.head(), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", int(df.isnull().sum().sum()))
    st.write("Duplicate records:", int(df.duplicated().sum()))

    with st.expander("Descriptive statistics"):
        st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Price range distribution")
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels = [CATEGORY_MAP.get(i, str(i)) for i in counts.index]
    sns.barplot(x=labels, y=counts.values, ax=ax)
    ax.set_xlabel("Price category")
    ax.set_ylabel("Count")
    st.pyplot(fig)

# ---------------------------------------------------------- evaluation
with tab_eval:
    st.subheader("Performance on the 20% test set")
    st.caption(f"Train shape: {train_shape} | Test shape: {test_shape}")

    cols = st.columns(4)
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value * 100:.2f}%")

    st.subheader("Confusion matrix")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

# ---------------------------------------------------- feature importance
with tab_feat:
    st.subheader("Which specifications matter most?")
    importance = (
        pd.Series(model.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=importance.values, y=importance.index, ax=ax)
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    st.pyplot(fig)
    st.success(f"Most important feature: **{importance.index[0]}**")

# ------------------------------------------------------------- predict
with tab_pred:
    st.subheader("Enter phone specifications")
    st.caption("Defaults are the dataset medians. Change any value and click Predict.")

    values = {}
    cols = st.columns(3)
    for i, feature in enumerate(X.columns):
        col = cols[i % 3]
        series = X[feature]
        unique_vals = set(series.dropna().unique())

        if unique_vals.issubset({0, 1}):
            default = int(series.median()) if series.median() in (0, 1) else 0
            values[feature] = col.selectbox(
                feature, [0, 1], index=default, key=f"in_{feature}"
            )
        elif pd.api.types.is_integer_dtype(series):
            lo, hi = int(series.min()), int(series.max())
            values[feature] = col.number_input(
                feature,
                min_value=min(lo, 0),
                value=int(series.median()),
                step=1,
                key=f"in_{feature}",
                help=f"Dataset range: {lo} to {hi}",
            )
        else:
            lo, hi = float(series.min()), float(series.max())
            values[feature] = col.number_input(
                feature,
                min_value=min(lo, 0.0),
                value=float(series.median()),
                step=0.1,
                key=f"in_{feature}",
                help=f"Dataset range: {lo:.2f} to {hi:.2f}",
            )

    if st.button("Predict price range", type="primary"):
        new_phone = pd.DataFrame([values])[X.columns]
        pred = int(model.predict(new_phone)[0])
        proba = model.predict_proba(new_phone)[0]

        st.success(f"Predicted class: **{pred}**  →  **{CATEGORY_MAP.get(pred, pred)}**")

        prob_df = pd.DataFrame(
            {"Category": [CATEGORY_MAP.get(int(c), str(c)) for c in model.classes_],
             "Probability": proba}
        ).set_index("Category")
        st.bar_chart(prob_df)

st.divider()
st.caption(
    "Note: the dataset has only 100 records, so results can change with a different train/test split."
)
