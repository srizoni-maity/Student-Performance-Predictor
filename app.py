# app.py
"""
Advanced Student Performance Streamlit App
- Upload CSV or use local students_data_expanded_clean.csv
- Auto-detect CGPA-like column
- Preprocess (fill NA, one-hot encode)
- Train regressor & classifier (RandomForest)
- Interactive Plotly visualizations
- Student-level prediction (handles numeric + categorical inputs)
- Export predictions & HTML report
"""

import streamlit as st
st.set_page_config(page_title="Student Performance Dashboard", layout="wide", page_icon="🎓")

import pandas as pd
import numpy as np
import joblib
import base64
from datetime import datetime
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix)

import plotly.express as px
import plotly.graph_objects as go

# -----------------------
# Styling & header
# -----------------------
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg,#f8fcff 0%, #ffffff 100%); }
    .card { background: linear-gradient(90deg,#ffffff,#f7fbff); border-radius:14px; padding:16px; box-shadow:0 12px 30px rgba(11,61,145,0.06); }
    .title { font-size:34px; font-weight:700; color:#0b3d91; margin-bottom:6px; }
    .subtitle { color:#546e7a; margin-top:0; margin-bottom:12px; }
    .small { color:#6b7280; font-size:13px; }
    .metric-box { border-radius:12px; padding:12px; background:white; box-shadow:0 6px 18px rgba(11,61,145,0.03); }
    </style>
    """, unsafe_allow_html=True
)

st.markdown("<div class='title'>🎓 Student Performance — Interactive Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload data, train models, explore interactive visuals and predict per-student CGPA</div>", unsafe_allow_html=True)

# -----------------------
# Helper functions
# -----------------------
def detect_cgpa_col(df):
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric:
        return None
    candidates = [c for c in numeric if any(k in c.lower() for k in ("cgpa","gpa","current cgpa","score","marks","percentage","percent"))]
    if candidates:
        return candidates[0]
    return max(numeric, key=lambda c: df[c].var())

def fill_missing(df):
    df = df.copy()
    for c in df.columns:
        if df[c].isna().sum():
            if df[c].dtype.kind in 'biufc':
                df[c] = df[c].fillna(df[c].median())
            else:
                try:
                    df[c] = df[c].fillna(df[c].mode().iloc[0])
                except Exception:
                    df[c] = df[c].fillna("Unknown")
    return df

def preprocess(df, cgpa_col, pass_threshold):
    df = df.copy()
    df = fill_missing(df)
    df = df.rename(columns={cgpa_col: "cgpa"})
    # create pass/fail
    df["passed"] = (df["cgpa"] >= pass_threshold).astype(int)

    # drop id-like columns (leave them if needed)
    drop_cands = [c for c in df.columns if c.lower() in ("timestamp","full name","name","student_name","id","roll","registration","email","phone")]
    for c in drop_cands:
        if c in df.columns:
            df = df.drop(columns=c)

    X = pd.get_dummies(df.drop(columns=["cgpa","passed"]), drop_first=True)
    return X, df["cgpa"], df["passed"], df

def metrics_reg(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred)**0.5
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

def metrics_clf(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    return acc, prec, rec, f1

def plot_confusion_matrix(cm, labels=None):
    if labels is None:
        labels = ["0","1"]
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale='Greens',
        showscale=True,
        hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>'
    ))
    fig.update_layout(title="Confusion matrix", xaxis_title="Predicted", yaxis_title="Actual", height=420)
    return fig

def df_to_download_link(df, filename="predictions.csv"):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f"data:file/csv;base64,{b64}"

def save_html_report_interactive(df_full, results, path="students_report_interactive.html"):
    import plotly.io as pio
    parts = []
    fig_hist = px.histogram(df_full, x="cgpa", nbins=20, title="CGPA distribution")
    parts.append(pio.to_html(fig_hist, full_html=False, include_plotlyjs='cdn'))
    fig_scatter = px.scatter(x=results["y_reg_test"], y=results["y_reg_pred"], labels={'x':'Actual CGPA','y':'Predicted CGPA'}, title="Predicted vs Actual CGPA")
    parts.append(pio.to_html(fig_scatter, full_html=False, include_plotlyjs=False))
    fig_cm = plot_confusion_matrix(results["confusion_matrix"], labels=["Fail","Pass"])
    parts.append(pio.to_html(fig_cm, full_html=False, include_plotlyjs=False))
    html = f"<html><head><meta charset='utf-8'><title>Student Report</title></head><body><h1>Student Performance Report</h1><p>Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</p>"
    for p in parts:
        html += p
    html += "</body></html>"
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path

# -----------------------
# Sidebar: upload + settings
# -----------------------
st.sidebar.header("Upload & settings")
uploaded = st.sidebar.file_uploader("Upload a CSV file (optional)", type=["csv"])
use_local = False
if uploaded is None:
    try:
        local_df = pd.read_csv("students_data_expanded_clean.csv")
        use_local = st.sidebar.checkbox("Use local students_data_expanded_clean.csv", value=True)
        if not use_local:
            local_df = None
    except Exception:
        local_df = None
else:
    local_df = pd.read_csv(uploaded)

pass_threshold = st.sidebar.slider("Pass threshold (CGPA)", min_value=0.0, max_value=100.0, value=6.78, step=0.01)
train_now = st.sidebar.button("Train models now")
retrain_each = st.sidebar.checkbox("Retrain on every run", value=False)
save_models = st.sidebar.checkbox("Save trained models", value=True)

# -----------------------
# Main: load/preview
# -----------------------
st.markdown("## 1) Dataset")
if local_df is None:
    st.info("No CSV provided. Upload a CSV via the sidebar or place `students_data_expanded_clean.csv` in this folder.")
    st.stop()

df = local_df.copy()
st.write("Preview (first 8 rows):")
st.dataframe(df.head(8))

# detect cgpa column
cgpa_col = detect_cgpa_col(df)
if cgpa_col is None:
    st.error("Could not find numeric column to use as CGPA. Ensure dataset has numeric score column(s).")
    st.stop()

st.success(f"Detected CGPA-like column: **{cgpa_col}** (you can change pass threshold in sidebar)")

# preprocess
X, y_reg, y_clf, df_full = preprocess(df, cgpa_col, pass_threshold)

st.markdown("### Features (after one-hot encoding)")
st.write(f"Feature matrix shape: {X.shape}")
with st.expander("Show feature columns"):
    st.write(X.columns.tolist())

# -----------------------
# Train or load models
# -----------------------
model_reg = None
model_clf = None
results = {}

saved_reg_path = "rf_regressor_streamlit.joblib"
saved_clf_path = "rf_classifier_streamlit.joblib"

def train_models(X, y_reg, y_clf):
    strat = y_clf if len(y_clf.unique())>1 else None
    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.20, random_state=42, stratify=strat)
    reg = RandomForestRegressor(n_estimators=150, random_state=42)
    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    reg.fit(X_train, y_reg_train)
    clf.fit(X_train, y_clf_train)
    y_reg_pred = reg.predict(X_test)
    y_clf_pred = clf.predict(X_test)
    mae, rmse, r2 = metrics_reg(y_reg_test, y_reg_pred)
    acc, prec, rec, f1 = metrics_clf(y_clf_test, y_clf_pred)
    res = {
        "model_reg": reg, "model_clf": clf,
        "X_test": X_test, "y_reg_test": y_reg_test,
        "y_clf_test": y_clf_test, "y_reg_pred": y_reg_pred,
        "y_clf_pred": y_clf_pred, "mae": mae, "rmse": rmse,
        "r2": r2, "acc": acc, "prec": prec, "rec": rec, "f1": f1,
        "clf_report": classification_report(y_clf_test, y_clf_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_clf_test, y_clf_pred)
    }
    return res

# decision: train if button pressed, or retrain_each True, or no saved models
if train_now or retrain_each or not (st.sidebar.checkbox("Disable auto-load saved models", value=False) and False):
    with st.spinner("Training models..."):
        try:
            results = train_models(X, y_reg, y_clf)
            model_reg = results["model_reg"]
            model_clf = results["model_clf"]
            st.success("Models trained.")
            if save_models:
                joblib.dump(model_reg, saved_reg_path)
                joblib.dump(model_clf, saved_clf_path)
                st.info(f"Saved models: {saved_reg_path}, {saved_clf_path}")
        except Exception as e:
            st.error("Error during training: " + str(e))
            st.stop()
else:
    # try to load saved models
    try:
        model_reg = joblib.load(saved_reg_path)
        model_clf = joblib.load(saved_clf_path)
        st.info("Loaded saved models from disk.")
        # compute predictions on a test split to show visuals
        strat = y_clf if len(y_clf.unique())>1 else None
        X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
            X, y_reg, y_clf, test_size=0.20, random_state=42, stratify=strat)
        y_reg_pred = model_reg.predict(X_test)
        y_clf_pred = model_clf.predict(X_test)
        mae, rmse, r2 = metrics_reg(y_reg_test, y_reg_pred)
        acc, prec, rec, f1 = metrics_clf(y_clf_test, y_clf_pred)
        results = {
            "model_reg": model_reg, "model_clf": model_clf,
            "X_test": X_test, "y_reg_test": y_reg_test,
            "y_clf_test": y_clf_test, "y_reg_pred": y_reg_pred,
            "y_clf_pred": y_clf_pred, "mae": mae, "rmse": rmse,
            "r2": r2, "acc": acc, "prec": prec, "rec": rec, "f1": f1,
            "clf_report": classification_report(y_clf_test, y_clf_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_clf_test, y_clf_pred)
        }
    except Exception:
        st.warning("No saved models found. Press 'Train models now' to train.")

# -----------------------
# Show metrics & plots
# -----------------------
if results:
    st.markdown("## 2) Model Metrics")
    col1, col2, col3, col4, col5, col6, col7 = st.columns([1,1,1,1,1,1,1])
    col1.metric("MAE", f"{results['mae']:.3f}")
    col2.metric("RMSE", f"{results['rmse']:.3f}")
    col3.metric("R²", f"{results['r2']:.3f}")
    col4.metric("Accuracy", f"{results['acc']:.3f}")
    col5.metric("Precision", f"{results['prec']:.3f}")
    col6.metric("Recall", f"{results['rec']:.3f}")
    col7.metric("F1", f"{results['f1']:.3f}")

    st.markdown("### 3) Interactive Visualizations")
    # layout: histogram + box + violin in 1 row
    fig_hist = px.histogram(df_full, x="cgpa", nbins=20, title="CGPA Distribution", color_discrete_sequence=["#1f77b4"])
    fig_box = px.box(df_full, y="cgpa", title="CGPA Box Plot", color_discrete_sequence=["#ff7f0e"])
    fig_violin = px.violin(df_full, y="cgpa", box=True, title="CGPA Violin", color_discrete_sequence=["#2ca02c"])
    r1c1, r1c2, r1c3 = st.columns([1.2,0.6,0.6])
    r1c1.plotly_chart(fig_hist, use_container_width=True)
    r1c2.plotly_chart(fig_box, use_container_width=True)
    r1c3.plotly_chart(fig_violin, use_container_width=True)

    # Pred vs Actual scatter
    scatter = px.scatter(x=results["y_reg_test"], y=results["y_reg_pred"], labels={"x":"Actual CGPA","y":"Predicted CGPA"},
                         title="Predicted vs Actual CGPA (test set)", opacity=0.75)
    scatter.add_traces(go.Scatter(x=[min(results["y_reg_test"].min(), results["y_reg_pred"].min()),
                                     max(results["y_reg_test"].max(), results["y_reg_pred"].max())],
                                 y=[min(results["y_reg_test"].min(), results["y_reg_pred"].min()),
                                    max(results["y_reg_test"].max(), results["y_reg_pred"].max())],
                                 mode='lines', line=dict(dash='dash', color='gray')))
    st.plotly_chart(scatter, use_container_width=True)

    # Confusion matrix & feature importances side-by-side
    fig_cm = plot_confusion_matrix(results["confusion_matrix"], labels=["Fail","Pass"])
    feat_imp = pd.Series(results["model_reg"].feature_importances_, index=results["X_test"].columns).sort_values(ascending=False).head(15)
    fig_imp = px.bar(x=feat_imp.values[::-1], y=feat_imp.index[::-1], orientation='h', title="Top feature importances (Regressor)", labels={'x':'importance','y':'feature'})
    c1, c2 = st.columns([0.6,1.4])
    c1.plotly_chart(fig_cm, use_container_width=True)
    c2.plotly_chart(fig_imp, use_container_width=True)

    # Classification report text
    st.markdown("### 4) Classification report")
    st.code(results["clf_report"])

    # -----------------------
    # Student-level predictions (robust: numeric + categorical)
    # -----------------------
    st.markdown("### 5) Student-level predictions & download")
    # Build input UI automatically based on original (df_full) columns (excluding cgpa & passed)
    input_cols = [c for c in df_full.columns if c not in ("cgpa","passed")]
    st.write("Fill values for a single student below (app adapts to numeric and categorical inputs).")
    with st.form("single_predict_form"):
        user_vals = {}
        # For readability, show columns grouped: numeric first then categorical
        numeric_cols = [c for c in input_cols if pd.api.types.is_numeric_dtype(df_full[c])]
        cat_cols = [c for c in input_cols if not pd.api.types.is_numeric_dtype(df_full[c])]
        st.markdown("**Numeric inputs**")
        for col in numeric_cols:
            lo = float(df_full[col].min())
            hi = float(df_full[col].max())
            step = (hi-lo)/100 if hi>lo else 1.0
            user_vals[col] = st.number_input(col, value=float(df_full[col].median()), min_value=lo, max_value=hi, step=step)
        st.markdown("**Categorical inputs**")
        for col in cat_cols:
            opts = df_full[col].dropna().unique().tolist()
            if len(opts) > 0:
                user_vals[col] = st.selectbox(col, options=opts)
            else:
                user_vals[col] = st.text_input(col, value="")
        submitted = st.form_submit_button("Predict single student")

    if submitted:
        # build single-row df and align columns to X
        single = pd.DataFrame([user_vals])
        single_enc = pd.get_dummies(single).reindex(columns=results["X_test"].columns, fill_value=0)
        try:
            pred_cgpa = results["model_reg"].predict(single_enc)[0]
            pred_pass = results["model_clf"].predict(single_enc)[0]
            st.success(f"🎯 Predicted CGPA: **{pred_cgpa:.3f}** — Predicted passed: **{int(pred_pass)}**")
        except Exception as e:
            st.error("Prediction failed. Make sure you filled inputs similar to training data.\n" + str(e))

    # show test set predictions and allow download
    df_test = results["X_test"].copy().reset_index(drop=True)
    df_test["actual_cgpa"] = results["y_reg_test"].reset_index(drop=True)
    df_test["predicted_cgpa"] = np.round(results["y_reg_pred"], 3)
    df_test["actual_passed"] = results["y_clf_test"].reset_index(drop=True)
    df_test["predicted_passed"] = results["y_clf_pred"].astype(int)
    st.markdown("#### Sample predictions (test set)")
    st.dataframe(df_test.head(12))
    csv_link = df_to_download_link(df_test, "predictions_test_set.csv")
    st.download_button("Download test-set predictions CSV", data=df_test.to_csv(index=False).encode(), file_name="predictions_test_set.csv", mime="text/csv")

    # Export interactive HTML report
    if st.button("Export interactive HTML report"):
        p = save_html_report_interactive(df_full, results, path="students_report_interactive.html")
        with open(p, "rb") as f:
            st.download_button("Download HTML report", data=f, file_name="students_report_interactive.html", mime="text/html")
        st.success("Export complete.")
else:
    st.info("Train models to view metrics and visualizations (use the sidebar).")
