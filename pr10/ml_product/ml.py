from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import importlib
import platform
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .reporting import tokenize

warnings.filterwarnings("ignore")

MODEL_CACHE = Path("/Users/andrey/Desktop/pr10/data/model_cache.joblib")
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


@dataclass
class EmbeddingBackend:
    mode: str
    model: object | None = None
    vectorizer: TfidfVectorizer | None = None
    reducer: TruncatedSVD | None = None

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        if self.mode == "sentence-transformer" and self.model is not None:
            return np.asarray(self.model.encode(texts, show_progress_bar=False))
        self.vectorizer = TfidfVectorizer(max_features=500)
        matrix = self.vectorizer.fit_transform(texts)
        n_components = min(64, matrix.shape[0] - 1, matrix.shape[1] - 1)
        n_components = max(2, n_components)
        self.reducer = TruncatedSVD(n_components=n_components, random_state=42)
        return self.reducer.fit_transform(matrix)

    def transform(self, texts: list[str]) -> np.ndarray:
        if self.mode == "sentence-transformer" and self.model is not None:
            return np.asarray(self.model.encode(texts, show_progress_bar=False))
        if self.vectorizer is None or self.reducer is None:
            raise ValueError("Fallback embedding backend is not fitted.")
        matrix = self.vectorizer.transform(texts)
        return self.reducer.transform(matrix)


@dataclass
class ModelArtifacts:
    embedding_name: str
    embedding_backend: EmbeddingBackend
    classifier_results: pd.DataFrame
    roc_curves: dict[str, pd.DataFrame]
    best_estimators: dict[str, object]
    sentiment_model_name: str
    sentiment_model: object
    sentiment_threshold: float
    clustering_df: pd.DataFrame
    cluster_summary: pd.DataFrame
    ts_forecast: pd.DataFrame


def _should_skip_native_boosters() -> bool:
    return platform.system() == "Darwin" and sys.version_info >= (3, 13)


def _safe_import_xgboost():
    if _should_skip_native_boosters():
        return None
    try:
        return importlib.import_module("xgboost").XGBClassifier
    except Exception:
        return None


def _safe_import_catboost():
    if _should_skip_native_boosters():
        return None
    try:
        return importlib.import_module("catboost").CatBoostClassifier
    except Exception:
        return None


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None = None) -> dict[str, float]:
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }
    if y_proba is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_proba)), 4)
    else:
        metrics["roc_auc"] = np.nan
    return metrics


def _create_embedding_backend() -> tuple[EmbeddingBackend, str]:
    if SentenceTransformer is not None:
        try:
            model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
            return EmbeddingBackend(mode="sentence-transformer", model=model), "SentenceTransformer"
        except Exception:
            pass

    return EmbeddingBackend(mode="tfidf-svd"), "TF-IDF + SVD (fallback)"


def _get_model_specs() -> dict[str, tuple[object, dict, str]]:
    specs: dict[str, tuple[object, dict, str]] = {
        "LogisticRegression": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
            {
                "model__C": [0.5, 1.0, 2.0],
                "model__solver": ["lbfgs", "liblinear"],
                "model__class_weight": [None, "balanced"],
            },
            "native",
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42),
            {
                "n_estimators": [150, 250],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
            },
            "native",
        ),
        "MLPClassifier": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", MLPClassifier(max_iter=400, random_state=42)),
                ]
            ),
            {
                "model__hidden_layer_sizes": [(64,), (64, 32)],
                "model__alpha": [0.0001, 0.001],
                "model__learning_rate_init": [0.001, 0.01],
            },
            "native",
        ),
    }

    XGBClassifier = _safe_import_xgboost()
    if XGBClassifier is not None:
        specs["XGBoost"] = (
            XGBClassifier(
                random_state=42,
                eval_metric="logloss",
                n_estimators=120,
            ),
            {
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
                "subsample": [0.8, 1.0],
            },
            "native",
        )
    else:
        specs["XGBoost"] = (
            HistGradientBoostingClassifier(random_state=42),
            {
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5, None],
                "max_iter": [100, 200],
            },
            "fallback: HistGradientBoostingClassifier",
        )

    CatBoostClassifier = _safe_import_catboost()
    if CatBoostClassifier is not None:
        specs["CatBoost"] = (
            CatBoostClassifier(verbose=0, random_seed=42),
            {
                "depth": [4, 6],
                "learning_rate": [0.03, 0.1],
                "iterations": [100, 200],
            },
            "native",
        )
    else:
        specs["CatBoost"] = (
            ExtraTreesClassifier(random_state=42),
            {
                "n_estimators": [150, 250],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
            },
            "fallback: ExtraTreesClassifier",
        )
    return specs


def train_and_compare_models(df_binary: pd.DataFrame, force_retrain: bool = False) -> ModelArtifacts:
    if MODEL_CACHE.exists() and not force_retrain:
        try:
            return joblib.load(MODEL_CACHE)
        except Exception:
            pass

    texts = df_binary["review_text"].astype(str).tolist()
    y = df_binary["sentiment_binary"].to_numpy()
    embedding_backend, embedding_name = _create_embedding_backend()
    X_embed = embedding_backend.fit_transform(texts)
    X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
        X_embed,
        y,
        np.arange(len(y)),
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    results: list[dict[str, object]] = []
    roc_curves: dict[str, pd.DataFrame] = {}
    best_estimators: dict[str, object] = {}

    for model_name, (model, grid, implementation) in _get_model_specs().items():
        model.fit(X_train, y_train)
        y_pred_base = model.predict(X_test)
        y_proba_base = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        base_metrics = compute_metrics(y_test, y_pred_base, y_proba_base)

        search = GridSearchCV(
            estimator=model,
            param_grid=grid,
            scoring="f1",
            cv=3,
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        y_pred_tuned = best_model.predict(X_test)
        y_proba_tuned = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else None
        tuned_metrics = compute_metrics(y_test, y_pred_tuned, y_proba_tuned)
        best_estimators[model_name] = best_model

        if y_proba_tuned is not None:
            fpr, tpr, _ = roc_curve(y_test, y_proba_tuned)
            roc_curves[model_name] = pd.DataFrame({"fpr": fpr, "tpr": tpr})

        for stage, metrics, params in [
            ("before_tuning", base_metrics, "default"),
            ("after_tuning", tuned_metrics, str(search.best_params_)),
        ]:
            results.append(
                {
                    "model": model_name,
                    "stage": stage,
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "roc_auc": metrics["roc_auc"],
                    "params": params,
                    "implementation": implementation,
                }
            )

    results_df = pd.DataFrame(results).sort_values(["stage", "f1"], ascending=[True, False])
    best_row = results_df[results_df["stage"] == "after_tuning"].sort_values("f1", ascending=False).iloc[0]
    sentiment_model_name = str(best_row["model"])
    sentiment_model = best_estimators[sentiment_model_name]

    clustering_df, cluster_summary = build_clusters(df_binary, X_embed)
    ts_forecast = build_review_forecast(df_binary)

    artifacts = ModelArtifacts(
        embedding_name=embedding_name,
        embedding_backend=embedding_backend,
        classifier_results=results_df,
        roc_curves=roc_curves,
        best_estimators=best_estimators,
        sentiment_model_name=sentiment_model_name,
        sentiment_model=sentiment_model,
        sentiment_threshold=0.5,
        clustering_df=clustering_df,
        cluster_summary=cluster_summary,
        ts_forecast=ts_forecast,
    )
    if embedding_backend.mode != "sentence-transformer":
        joblib.dump(artifacts, MODEL_CACHE)
    return artifacts


def predict_sentiment(text: str, artifacts: ModelArtifacts) -> tuple[str, float]:
    if getattr(artifacts, "embedding_backend", None) is not None:
        embed = artifacts.embedding_backend.transform([text])
    else:
        embed = np.array([[0.0]])
    proba = float(artifacts.sentiment_model.predict_proba(embed)[:, 1][0])
    label = "positive" if proba >= artifacts.sentiment_threshold else "negative"
    confidence = proba if label == "positive" else 1 - proba
    return label, round(confidence * 100, 2)


def build_review_forecast(df_binary: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df_binary.groupby(df_binary["order_date"].dt.date)
        .size()
        .reset_index(name="review_count")
        .rename(columns={"order_date": "date"})
    )
    daily["order_date"] = pd.to_datetime(daily["date"])
    daily = daily.drop(columns=["date"]).sort_values("order_date")
    if daily.shape[0] < 10:
        return daily.assign(predicted=np.nan)

    daily["day_of_week"] = daily["order_date"].dt.dayofweek
    for lag in [1, 2, 3]:
        daily[f"lag_{lag}"] = daily["review_count"].shift(lag)
    daily = daily.dropna().reset_index(drop=True)
    feature_cols = ["day_of_week", "lag_1", "lag_2", "lag_3"]
    model = LinearRegression()
    model.fit(daily[feature_cols].iloc[:-3], daily["review_count"].iloc[:-3])
    daily["predicted"] = np.nan
    daily.loc[daily.index[-3:], "predicted"] = model.predict(daily[feature_cols].iloc[-3:])
    daily["predicted"] = daily["predicted"].clip(lower=0)
    return daily


def build_clusters(df_binary: pd.DataFrame, embeddings: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    dbscan = DBSCAN(eps=1.5, min_samples=8)
    kmeans_labels = kmeans.fit_predict(embeddings)
    dbscan_labels = dbscan.fit_predict(embeddings)

    reducer = PCA(n_components=2, random_state=42) if embeddings.shape[1] >= 2 else None
    reduced = reducer.fit_transform(embeddings) if reducer is not None else np.column_stack([embeddings[:, 0], np.zeros(len(embeddings))])
    viz_df = df_binary[["review_text", "product", "rating", "sentiment"]].copy().reset_index(drop=True)
    viz_df["kmeans_cluster"] = kmeans_labels
    viz_df["dbscan_cluster"] = dbscan_labels
    viz_df["x"] = reduced[:, 0]
    viz_df["y"] = reduced[:, 1]

    rows = []
    for cluster_name, column in [("KMeans", "kmeans_cluster"), ("DBSCAN", "dbscan_cluster")]:
        for cluster_id, cluster_df in viz_df.groupby(column):
            words = []
            for text in cluster_df["review_text"]:
                words.extend(tokenize(text))
            top_words = ", ".join(pd.Series(words).value_counts().head(10).index.tolist())
            rows.append(
                {
                    "method": cluster_name,
                    "cluster": int(cluster_id),
                    "size": int(cluster_df.shape[0]),
                    "positive_share": round(float((cluster_df["sentiment"] == "positive").mean() * 100), 2),
                    "top_words": top_words,
                }
            )
    return viz_df, pd.DataFrame(rows)
