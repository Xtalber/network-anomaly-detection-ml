"""Automated tests for Network Anomaly Detection."""
import json
from pathlib import Path
from src.data_loader import load_data
from src.preprocessing import prepare_data


def test_data_and_preprocessing():
    root = Path(__file__).resolve().parent.parent
    df, target_col = load_data(root / "data" / "raw")
    assert len(df) >= 25
    X_train, X_test, y_train, y_test, _ = prepare_data(df, target_col)
    assert len(X_train) > 0 and len(X_test) > 0
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)


def test_metrics_report_exists():
    root = Path(__file__).resolve().parent.parent
    metrics_path = root / "reports" / "metrics.json"
    assert metrics_path.exists()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "best_model" in data["evaluation"]
    assert len(data["evaluation"]["models"]) >= 1
