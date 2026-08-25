import numpy as np

from src.generate_data import generate_dataset
from src.train import candidate_models, evaluate, select_threshold


def test_generated_dataset_is_reproducible():
    first = generate_dataset(200, seed=7)
    second = generate_dataset(200, seed=7)
    assert first.equals(second)


def test_generated_dataset_has_valid_target_and_no_missing_values():
    data = generate_dataset(500)
    assert set(data["failure_next_30_days"].unique()).issubset({0, 1})
    assert data["failure_next_30_days"].nunique() == 2
    assert not data.isna().any().any()


def test_all_candidate_models_fit_and_return_probabilities():
    data = generate_dataset(300)
    X = data.drop(columns=["machine_id", "failure_next_30_days"])
    y = data["failure_next_30_days"]
    for model in candidate_models(X).values():
        model.fit(X, y)
        probabilities = model.predict_proba(X.iloc[:10])[:, 1]
        assert probabilities.shape == (10,)
        assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_threshold_selection_and_metrics_are_valid():
    y = np.array([0, 0, 0, 1, 1, 1])
    probability = np.array([0.05, 0.20, 0.45, 0.40, 0.70, 0.90])
    threshold = select_threshold(y, probability, min_recall=0.66)
    metrics, predictions = evaluate(y, probability, threshold)
    assert 0.10 <= threshold <= 0.90
    assert 0 <= metrics["f1"] <= 1
    assert len(predictions) == len(y)

