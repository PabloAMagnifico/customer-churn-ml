from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.features.pipeline import build_preprocessor


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "customer_churn_sample.csv"


def test_dataset_fixture_exists_and_target_present():
    assert FIXTURE.is_file()

    df = pd.read_csv(FIXTURE)

    assert df.shape == (500, 21)
    assert "Churn" in df.columns
    assert df["Churn"].isin(["Yes", "No"]).all()
    assert "customerID" in df.columns


def test_preprocessing_and_model_pipeline_fit():
    df = pd.read_csv(FIXTURE)

    X = df.drop(columns=["Churn", "customerID"])
    y = (df["Churn"] == "Yes").astype(int)

    pipe = Pipeline([
        ("preprocess", build_preprocessor()),
        (
            "model",
            LogisticRegression(
                max_iter=2000,
                solver="liblinear",
                random_state=42,
            ),
        ),
    ])

    pipe.fit(X, y)

    probabilities = pipe.predict_proba(X.head(5))[:, 1]

    assert len(probabilities) == 5
    assert ((probabilities >= 0) & (probabilities <= 1)).all()