from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml_product.data_utils import load_and_prepare_data
from ml_product.ml import ModelArtifacts, compute_metrics, predict_sentiment
from ml_product.privacy import mask_name, mask_phone
from ml_product.recommender import recommend_for_user


class DummyModel:
    def predict_proba(self, X):
        return np.array([[0.2, 0.8] for _ in range(len(X))])


def test_mask_phone():
    assert mask_phone("+79991234567") == "+799***4567"


def test_mask_name():
    assert mask_name("Алексей") == "Ал***ей"


def test_load_and_prepare_data():
    prepared = load_and_prepare_data(force_rebuild=True)
    assert {"review_text", "sentiment", "user_name", "phone"}.issubset(prepared.dataframe.columns)
    assert prepared.dataframe.shape[0] >= 200
    assert prepared.binary_df["sentiment_binary"].isin([0, 1]).all()


def test_compute_metrics():
    metrics = compute_metrics(np.array([1, 0, 1, 1]), np.array([1, 0, 0, 1]), np.array([0.9, 0.1, 0.4, 0.8]))
    assert metrics["accuracy"] == 0.75
    assert metrics["f1"] > 0


def test_predict_sentiment():
    artifacts = ModelArtifacts(
        embedding_name="fallback",
        embedding_backend=None,
        classifier_results=pd.DataFrame(),
        roc_curves={},
        best_estimators={},
        sentiment_model_name="dummy",
        sentiment_model=DummyModel(),
        sentiment_threshold=0.5,
        clustering_df=pd.DataFrame(),
        cluster_summary=pd.DataFrame(),
        ts_forecast=pd.DataFrame(),
    )
    label, confidence = predict_sentiment("Отличный товар, рекомендую", artifacts)
    assert label == "positive"
    assert confidence == 80.0


def test_recommendations_return_rows():
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2", "u3", "u3"],
            "product": ["A", "B", "A", "C", "B", "C"],
            "rating": [5, 4, 5, 5, 4, 5],
        }
    )
    recs = recommend_for_user("u1", df, top_n=2)
    assert not recs.empty
    assert "product" in recs.columns
