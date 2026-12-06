"""Data loader for Network Anomaly Detection (KDD Cup 1999 HTTP)."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_kddcup99


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    ds = fetch_kddcup99(subset="http", percent10=True, as_frame=True)
    df = ds.frame.copy()
    target_col = ds.target.name if ds.target is not None else df.columns[-1]
    for col in df.columns:
        if col == target_col:
            df[col] = df[col].apply(lambda x: x.decode("utf-8", errors="ignore") if isinstance(x, bytes) else str(x))
            df[col] = df[col].apply(lambda v: 0 if str(v).strip(".") == "normal" else 1)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna().reset_index(drop=True), target_col
