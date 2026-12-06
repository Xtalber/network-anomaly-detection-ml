# Network Anomaly Detection

Unsupervised network anomaly detection on KDD Cup 99 HTTP traffic using Isolation Forest and Local Outlier Factor.

## Project Architecture

```text
network-anomaly-detection-ml/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** KDD Cup 1999 HTTP Traffic Dataset
- **Source:** scikit-learn `fetch_kddcup99(subset='http', percent10=True)` (58,725 HTTP connections)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `58725`
- **N Cols:** `4`
- **N Classes:** `2`
- **Missing Values:** `0`
- **Class Distribution:** `{'0': 56516, '1': 2209}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `IsolationForest`

| Model | accuracy | precision | recall | f1 | roc_auc |
|---|---:|---:|---:|---:|---:|
| IsolationForest | 0.957 | 0.211 | 0.052 | 0.0835 | 0.9925 |
| LocalOutlierFactor | 0.9209 | 0.0397 | 0.0475 | 0.0433 | 0.2932 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Correlation Heatmap
![eda_correlation_heatmap](reports/figures/eda_correlation_heatmap.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/network-anomaly-detection-ml.git
cd network-anomaly-detection-ml
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Unsupervised contamination threshold sensitivity affects false-positive alert volume.
- KDD99 reflects simulated 1999 HTTP traffic rather than modern TLS/HTTP3 workloads.

## Future Improvements

- Add deep autoencoder reconstruction-error scoring with dynamic thresholding.
- Validate on modern CICIDS2017 and UNSW-NB15 flow datasets.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps (`2026-12-06`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
