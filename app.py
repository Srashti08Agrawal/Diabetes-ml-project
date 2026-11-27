import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

st.set_page_config(page_title="30-Day Readmission Risk", layout="wide")

ART = "artifacts"


@st.cache_data
def load_scores():
    return pd.read_csv(os.path.join(ART, "test_scores.csv"))


@st.cache_data
def load_metrics():
    with open(os.path.join(ART, "metrics.json")) as f:
        return json.load(f)


@st.cache_resource
def load_model():
    return joblib.load(os.path.join(ART, "model.joblib"))


scores = load_scores()
meta = load_metrics()
y = scores["y_true"].to_numpy()
p = scores["proba"].to_numpy()
prevalence = y.mean()

st.title("Diabetes 30-Day Readmission Risk")
page = st.sidebar.radio("Page", ["Model performance", "Score patients"])

# ------------------------------------------------------------------ page 1
if page == "Model performance":
    st.sidebar.header("Decision threshold")
    thr = st.sidebar.slider("Risk threshold", 0.05, 0.95,
                            float(meta.get("threshold", 0.55)), 0.01)

    pred = (p >= thr).astype(int)
    prec = precision_score(y, pred, zero_division=0)
    rec = recall_score(y, pred)
    flagged = pred.mean() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("PR-AUC", f"{average_precision_score(y, p):.3f}",
              help=f"Random ranking would give about {prevalence:.2f}")
    c2.metric("ROC-AUC", f"{roc_auc_score(y, p):.3f}")
    c3.metric("Recall", f"{rec:.3f}")
    c4.metric("Precision", f"{prec:.3f}")
    c5.metric("% patients flagged", f"{flagged:.1f}%")

    st.caption(
        f"Readmission rate in test set: {prevalence:.1%}. "
        f"At this threshold the model is {prec / prevalence:.1f}x better than "
        f"random at picking patients who return within 30 days."
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Precision-Recall curve")
        pr, rc, th = precision_recall_curve(y, p)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(rc, pr, label="Model")
        ax.axhline(prevalence, color="grey", linestyle="--", label="Random")
        ax.scatter([rec], [prec], color="red", zorder=5, label="Chosen threshold")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend()
        st.pyplot(fig)

    with right:
        st.subheader("Confusion matrix")
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        cm = pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Actual: not readmitted", "Actual: readmitted <30d"],
            columns=["Predicted: no", "Predicted: yes"],
        )
        st.dataframe(cm, use_container_width=True)

        st.subheader("Score distribution")
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        ax2.hist(p[y == 0], bins=40, alpha=0.6, label="Not readmitted", density=True)
        ax2.hist(p[y == 1], bins=40, alpha=0.6, label="Readmitted <30d", density=True)
        ax2.axvline(thr, color="red", linestyle="--")
        ax2.set_xlabel("Predicted risk")
        ax2.legend()
        st.pyplot(fig2)

    st.subheader("Capacity view: flag the top N% highest-risk patients")
    k = st.slider("Share of patients the hospital can follow up", 5, 50, 15, 5)
    cut = np.quantile(p, 1 - k / 100)
    pk = (p >= cut).astype(int)
    k1, k2, k3 = st.columns(3)
    k1.metric(f"Precision @ top {k}%", f"{precision_score(y, pk, zero_division=0):.3f}")
    k2.metric(f"Recall @ top {k}%", f"{recall_score(y, pk):.3f}")
    k3.metric("Lift", f"{precision_score(y, pk, zero_division=0) / prevalence:.2f}x")

    st.subheader("Threshold table")
    rows = []
    for t in np.arange(0.30, 0.76, 0.05):
        pr_t = (p >= t).astype(int)
        rows.append({
            "threshold": round(t, 2),
            "recall": recall_score(y, pr_t),
            "precision": precision_score(y, pr_t, zero_division=0),
            "% flagged": pr_t.mean() * 100,
        })
    st.dataframe(pd.DataFrame(rows).round(3), use_container_width=True)

# ------------------------------------------------------------------ page 2
else:
    st.subheader("Score patients with the saved model")
    st.write("Upload a CSV with the same columns the model was trained on "
             "(the raw features, before preprocessing).")

    thr = st.sidebar.slider("Risk threshold", 0.05, 0.95,
                            float(meta.get("threshold", 0.55)), 0.01)

    sample_path = os.path.join(ART, "sample_patients.csv")
    if os.path.exists(sample_path):
        with open(sample_path, "rb") as f:
            st.download_button("Download a sample file", f, "sample_patients.csv")

    up = st.file_uploader("Patient CSV", type="csv")
    if up is not None:
        df = pd.read_csv(up, keep_default_na=False, na_values=[""])

        text_cols = [
            "race", "gender", "admission_type_id", "discharge_disposition_id",
            "admission_source_id", "payer_code", "medical_specialty",
            "max_glu_serum", "A1Cresult", "metformin", "insulin", "change",
            "diabetesMed", "diag_1_group", "diag_2_group", "diag_3_group",
        ]
        for c in text_cols:
            if c in df.columns:
                df[c] = df[c].where(df[c].isna(), df[c].astype(str))
        try:
            model = load_model()
            risk = model.predict_proba(df)[:, 1]
        except Exception as e:
            st.error(f"Could not score this file: {e}")
        else:
            out = df.copy()
            out["risk_score"] = risk.round(3)
            out["flagged"] = (risk >= thr).astype(int)
            a, b = st.columns(2)
            a.metric("Patients scored", len(out))
            b.metric("Flagged high risk", f"{out['flagged'].mean() * 100:.1f}%")
            st.dataframe(out.sort_values("risk_score", ascending=False),
                         use_container_width=True)
            st.download_button("Download results", out.to_csv(index=False),
                               "scored_patients.csv")