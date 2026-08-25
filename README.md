# Agricultural Machine Failure Prediction

Machine learning portfolio project for predicting maintenance risk in agricultural machinery. The project demonstrates an end-to-end, reproducible workflow: synthetic data generation, preprocessing, model comparison, cross-validation, threshold selection, evaluation, and feature importance.

> **Privacy note:** all records are synthetic. No employer, customer, dealership, John Deere, or proprietary platform data is used.

## Business question

Can operational and sensor indicators identify machines with elevated failure risk early enough to support preventive inspection?

The target is `failure_next_30_days`, a binary indicator of whether a machine is expected to fail within the following 30 days.

## What this project proves

- Python for reproducible data workflows
- Pandas and NumPy for data preparation
- Scikit-learn pipelines and preprocessing
- Classification model comparison
- Stratified cross-validation
- Precision, recall, F1, ROC-AUC, PR-AUC and confusion matrix
- Decision-threshold selection based on maintenance priorities
- Permutation feature importance
- Automated tests

## Models

1. Logistic Regression — interpretable baseline
2. Random Forest — nonlinear ensemble model
3. HistGradientBoosting — gradient-boosted decision trees

The final model is selected by mean cross-validated PR-AUC, which is appropriate when the positive class is less frequent. The decision threshold is selected on the validation set to maximize F1 while requiring recall of at least 0.70.

## Baseline results

The deterministic dataset contains 3,000 observations and a 7.6% positive-class rate. In the current run:

- Selected model: Random Forest
- Mean cross-validated ROC-AUC: 0.839
- Mean cross-validated PR-AUC: 0.467
- Held-out test ROC-AUC: 0.837
- Held-out test PR-AUC: 0.441
- Held-out test F1: 0.333 at a validation-selected threshold of 0.35

These results are stored in machine-readable CSV and JSON files. They should be interpreted as methodological evidence on synthetic data, not as claims about field performance.

## Project structure

```text
agricultural-machine-failure-ml/
├── data/
│   └── README.md
├── results/
├── src/
│   ├── __init__.py
│   ├── generate_data.py
│   └── train.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Reproduce locally

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.generate_data
python -m src.train
python -m pytest -q
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m src.generate_data
python -m src.train
python -m pytest -q
```

## Generated outputs

- `data/agricultural_machine_telemetry.csv`
- `results/model_comparison.csv`
- `results/test_metrics.json`
- `results/confusion_matrix.csv`
- `results/feature_importance.csv`
- `results/test_predictions.csv`

## Responsible interpretation

This is a portfolio proof of concept, not a production maintenance system. Synthetic patterns can demonstrate methodology but cannot establish real-world performance. Deployment would require representative field data, temporal validation, calibration monitoring, cost-sensitive thresholds, and review by maintenance specialists.

## Author

Felipe Cristovao Bianchini Soares  
Agricultural Engineer and Data Analyst  
Research interests: precision agriculture, agricultural data science, IoT, predictive analytics, and smart farming.
