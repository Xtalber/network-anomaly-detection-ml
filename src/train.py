"""Unsupervised Network Anomaly Detection (IsolationForest & LOF)."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor


def train_and_evaluate(X_train, X_test, y_train, y_test, preprocessor, models_dir: Path, figures_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_tr = preprocessor.fit_transform(X_train)
    X_te = preprocessor.transform(X_test)
    contam = float(np.clip(y_train.mean(), 0.01, 0.25))

    iso = IsolationForest(contamination=contam, random_state=42, n_jobs=-1)
    iso.fit(X_tr)
    iso_scores = -iso.score_samples(X_te)
    iso_preds = np.where(iso.predict(X_te) == -1, 1, 0)

    lof = LocalOutlierFactor(n_neighbors=20, contamination=contam, novelty=True, n_jobs=-1)
    lof.fit(X_tr[:15000])
    lof_scores = -lof.score_samples(X_te)
    lof_preds = np.where(lof.predict(X_te) == -1, 1, 0)

    results = {}
    best_name, best_f1, best_preds, best_model = None, -1.0, None, None
    for name, preds, scores, mdl in [
        ("IsolationForest", iso_preds, iso_scores, iso),
        ("LocalOutlierFactor", lof_preds, lof_scores, lof),
    ]:
        f1 = float(f1_score(y_test, preds, zero_division=0))
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(f1, 4),
            "roc_auc": round(float(roc_auc_score(y_test, scores)), 4),
        }
        if f1 > best_f1:
            best_f1, best_name, best_preds, best_model = f1, name, preds, mdl

    joblib.dump({"preprocessor": preprocessor, "model": best_model}, models_dir / "best_model.joblib")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    names = list(results.keys())
    ax.bar(names, [results[n]["f1"] for n in names], color=["#2563eb", "#0ea5e9"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Anomaly Detection Comparison (F1)")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    cm = confusion_matrix(y_test, best_preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix ({best_name})")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    return {"best_model": best_name, "models": results}
