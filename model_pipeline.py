#!/usr/bin/env python3
"""
Student performance project:
- Loads CSV
- Auto-detects a CGPA-like column
- Creates 'passed' label (threshold 6.78)
- Trains RandomForest regressor and classifier
- Saves models, plots, and an aesthetic HTML report
Usage:
    python model_pipeline.py students_data_expanded_clean.csv
"""

import os, sys, base64
from datetime import datetime
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix)

OUT_DIR = "student_performance_output"
os.makedirs(OUT_DIR, exist_ok=True)

def find_cgpa_column(df):
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    # common candidate names
    for name in numeric:
        n = name.lower()
        if any(k in n for k in ("cgpa","gpa","current cgpa","current_gpa","score","marks","percentage","percent")):
            return name
    # fallback to numeric column with highest variance
    if numeric:
        return max(numeric, key=lambda c: df[c].var())
    raise ValueError("No numeric column found to use as cgpa.")

def prepare_data(csv_path, pass_threshold=6.78):
    df = pd.read_csv(csv_path)
    cgpa_col = find_cgpa_column(df)
    df = df.rename(columns={cgpa_col: "cgpa"})
    # Create binary pass/fail
    df['passed'] = (df['cgpa'] >= pass_threshold).astype(int)

    # Drop obvious identifier-like columns
    drop_candidates = [c for c in df.columns if c.lower() in ("timestamp","full name","name","student_name","id","roll","registration","email","phone")]
    df = df.drop(columns=drop_candidates, errors='ignore')

    # Fill missing values: numeric -> median, categorical -> mode
    for c in df.columns:
        if df[c].isna().sum() > 0:
            if df[c].dtype.kind in 'biufc':
                df[c] = df[c].fillna(df[c].median())
            else:
                df[c] = df[c].fillna(df[c].mode().iloc[0])

    # One-hot encode categorical features
    X = pd.get_dummies(df.drop(columns=['cgpa','passed']), drop_first=True)
    y_reg = df['cgpa']
    y_clf = df['passed']
    return X, y_reg, y_clf, df

def train_and_evaluate(X, y_reg, y_clf):
    # Stratify if both classes exist
    strat = y_clf if len(y_clf.unique()) > 1 else None
    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.20, random_state=42, stratify=strat)

    reg = RandomForestRegressor(n_estimators=150, random_state=42)
    clf = RandomForestClassifier(n_estimators=150, random_state=42)

    reg.fit(X_train, y_reg_train)
    clf.fit(X_train, y_clf_train)

    y_reg_pred = reg.predict(X_test)
    y_clf_pred = clf.predict(X_test)

    # Regression metrics
    mae = mean_absolute_error(y_reg_test, y_reg_pred)
    mse = mean_squared_error(y_reg_test, y_reg_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_reg_test, y_reg_pred)

    # Classification metrics
    acc = accuracy_score(y_clf_test, y_clf_pred)
    prec = precision_score(y_clf_test, y_clf_pred, zero_division=0)
    rec = recall_score(y_clf_test, y_clf_pred, zero_division=0)
    f1 = f1_score(y_clf_test, y_clf_pred, zero_division=0)
    clf_rep = classification_report(y_clf_test, y_clf_pred, zero_division=0)
    conf_mat = confusion_matrix(y_clf_test, y_clf_pred)

    # Save models
    joblib.dump(reg, os.path.join(OUT_DIR, "rf_regressor.joblib"))
    joblib.dump(clf, os.path.join(OUT_DIR, "rf_classifier.joblib"))

    # Pack results
    results = {
        "regressor": reg, "classifier": clf,
        "X_test": X_test, "y_reg_test": y_reg_test, "y_clf_test": y_clf_test,
        "y_reg_pred": y_reg_pred, "y_clf_pred": y_clf_pred,
        "mae": mae, "rmse": rmse, "r2": r2,
        "acc": acc, "prec": prec, "rec": rec, "f1": f1,
        "clf_report": clf_rep, "confusion_matrix": conf_mat
    }
    return results

def save_plots_and_report(df_full, results):
    # CGPA histogram
    plt.figure(figsize=(8,4))
    plt.hist(df_full["cgpa"].dropna(), bins=20)
    plt.title("Distribution of CGPA")
    plt.xlabel("CGPA")
    plt.ylabel("Count")
    hist_path = os.path.join(OUT_DIR, "cgpa_distribution.png")
    plt.tight_layout(); plt.savefig(hist_path); plt.close()

    # Pred vs Actual scatter
    plt.figure(figsize=(6,6))
    plt.scatter(results["y_reg_test"], results["y_reg_pred"], alpha=0.6)
    _min = min(results["y_reg_test"].min(), results["y_reg_pred"].min())
    _max = max(results["y_reg_test"].max(), results["y_reg_pred"].max())
    plt.plot([_min, _max], [_min, _max], linestyle="--")
    plt.xlabel("Actual CGPA"); plt.ylabel("Predicted CGPA"); plt.title("Predicted vs Actual CGPA")
    scatter_path = os.path.join(OUT_DIR, "pred_vs_actual.png")
    plt.tight_layout(); plt.savefig(scatter_path); plt.close()

    # Confusion matrix
    cm = results["confusion_matrix"]
    plt.figure(figsize=(4,4))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Greens)
    plt.title("Confusion matrix (pass=1)")
    plt.xlabel("Predicted label"); plt.ylabel("True label")
    for (i, j), val in np.ndenumerate(cm):
        plt.text(j, i, int(val), ha='center', va='center')
    confmat_path = os.path.join(OUT_DIR, "confusion_matrix.png")
    plt.tight_layout(); plt.savefig(confmat_path); plt.close()

    # Feature importances (regressor)
    feat_imp = pd.Series(results["regressor"].feature_importances_, index=results["X_test"].columns)
    feat_imp = feat_imp.sort_values(ascending=False).head(12)
    plt.figure(figsize=(8,4))
    feat_imp.plot(kind='bar')
    plt.title("Top feature importances (Regressor)")
    plt.tight_layout()
    featimp_path = os.path.join(OUT_DIR, "feature_importance.png")
    plt.savefig(featimp_path); plt.close()

    # Build HTML report with embedded images
    def img_to_b64(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')

    html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>Student Performance Report</title>
<style>
body{{font-family:Segoe UI,Roboto,Arial;margin:20px;background:linear-gradient(120deg,#f5f7fa,#e4eef7);}}
.card{{background:white;border-radius:12px;padding:18px;margin:14px 0;box-shadow:0 8px 24px rgba(20,20,40,0.06);}}
h1{{color:#173a5e}} .metrics{{display:flex;gap:12px;flex-wrap:wrap}} .metric{{flex:1 1 160px;padding:10px;border-radius:10px;background:linear-gradient(90deg,#fff,#f7fbff)}}
.small{{color:#666;font-size:0.9rem}}
.img{{max-width:100%;border-radius:8px;box-shadow:0 6px 18px rgba(20,20,40,0.06)}}
</style></head><body>
<h1>Student Performance — Model Report</h1>
<div class='card'><div class='small'>Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</div>
<h2>Key metrics</h2>
<div class='metrics'>
<div class='metric'><strong>MAE</strong><div>{results['mae']:.4f}</div></div>
<div class='metric'><strong>RMSE</strong><div>{results['rmse']:.4f}</div></div>
<div class='metric'><strong>R2</strong><div>{results['r2']:.4f}</div></div>
<div class='metric'><strong>Accuracy</strong><div>{results['acc']:.4f}</div></div>
<div class='metric'><strong>Precision</strong><div>{results['prec']:.4f}</div></div>
<div class='metric'><strong>Recall</strong><div>{results['rec']:.4f}</div></div>
<div class='metric'><strong>F1</strong><div>{results['f1']:.4f}</div></div>
</div></div>

<div class='card'><h3>CGPA distribution</h3><img class='img' src='data:image/png;base64,{img_to_b64(hist_path)}'></div>
<div class='card'><h3>Predicted vs Actual CGPA</h3><img class='img' src='data:image/png;base64,{img_to_b64(scatter_path)}'></div>
<div class='card'><h3>Confusion Matrix</h3><img class='img' src='data:image/png;base64,{img_to_b64(confmat_path)}'></div>
<div class='card'><h3>Top feature importances</h3><img class='img' src='data:image/png;base64,{img_to_b64(featimp_path)}'></div>

<div class='card'><h3>Classification report</h3><pre>{results['clf_report']}</pre></div>
</body></html>
"""
    report_path = os.path.join(OUT_DIR, "students_model_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path

def main():
    if len(sys.argv) < 2:
        print("Usage: python model_pipeline.py path/to/students_data_expanded_clean.csv")
        sys.exit(1)

    csv_path = sys.argv[1]
    print("Loading:", csv_path)
    X, y_reg, y_clf, df_full = prepare_data(csv_path)
    print("Features shape:", X.shape)
    print("Training models...")
    results = train_and_evaluate(X, y_reg, y_clf)
    print("Saving plots and HTML report...")
    report_path = save_plots_and_report(df_full, results)
    print("Done.")
    print("Output folder:", os.path.abspath(OUT_DIR))
    print("Open the report in your browser:", report_path)

if __name__ == "__main__":
    main()
