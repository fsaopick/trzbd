from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_interactions(base_df: pd.DataFrame, user_reviews_df: pd.DataFrame | None = None) -> pd.DataFrame:
    core = base_df[["user_id", "product", "rating"]].copy()
    if user_reviews_df is not None and not user_reviews_df.empty:
        extra = user_reviews_df[["user_id", "product", "rating"]].copy()
        extra["rating"] = extra["rating"].astype(float)
        core = pd.concat([core, extra], ignore_index=True)
    return core


def recommend_for_user(
    user_id: str,
    base_df: pd.DataFrame,
    user_reviews_df: pd.DataFrame | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    interactions = build_interactions(base_df, user_reviews_df)
    user_item = interactions.pivot_table(
        index="user_id",
        columns="product",
        values="rating",
        aggfunc="mean",
    )

    if user_id not in user_item.index:
        popular = (
            interactions.groupby("product")["rating"]
            .agg(["mean", "count"])
            .sort_values(["mean", "count"], ascending=False)
            .head(top_n)
            .reset_index()
        )
        popular["predicted_rating"] = popular["mean"].round(3)
        return popular[["product", "predicted_rating", "count"]]

    filled = user_item.fillna(0)
    similarities = cosine_similarity(filled)
    sim_df = pd.DataFrame(similarities, index=filled.index, columns=filled.index)
    neighbors = sim_df.loc[user_id].drop(user_id).sort_values(ascending=False).head(10)

    rated_products = set(user_item.loc[user_id].dropna().index)
    predictions = []
    for product in user_item.columns:
        if product in rated_products:
            continue
        candidate_ratings = user_item.loc[neighbors.index, product].dropna()
        if candidate_ratings.empty:
            continue
        weights = neighbors.loc[candidate_ratings.index]
        score = np.average(candidate_ratings, weights=np.maximum(weights, 1e-6))
        predictions.append(
            {
                "product": product,
                "predicted_rating": round(float(score), 3),
                "count": int(candidate_ratings.shape[0]),
            }
        )

    if not predictions:
        fallback = (
            interactions.groupby("product")["rating"]
            .agg(["mean", "count"])
            .sort_values(["mean", "count"], ascending=False)
            .head(top_n)
            .reset_index()
        )
        fallback["predicted_rating"] = fallback["mean"].round(3)
        return fallback[["product", "predicted_rating", "count"]]

    return pd.DataFrame(predictions).sort_values("predicted_rating", ascending=False).head(top_n)

