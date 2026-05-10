from __future__ import annotations

from pathlib import Path
from collections import Counter
import re

import matplotlib.pyplot as plt
import pandas as pd
try:
    from wordcloud import WordCloud
except Exception:
    WordCloud = None


STOP_WORDS = {
    "и", "в", "на", "но", "с", "по", "для", "из", "от", "к", "не", "без", "что",
    "очень", "это", "как", "же", "или", "а", "товар", "заказ", "пришел", "прошла",
}


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[а-яА-Яa-zA-Z]{3,}", str(text).lower()) if w not in STOP_WORDS]


def top_negative_words(df: pd.DataFrame, top_n: int = 5) -> list[tuple[str, int]]:
    words = []
    for text in df.loc[df["sentiment"] == "negative", "review_text"]:
        words.extend(tokenize(text))
    return Counter(words).most_common(top_n)


def top_products_by_positive_share(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    stats = (
        df.assign(is_positive=(df["sentiment"] == "positive").astype(int))
        .groupby("product")
        .agg(avg_rating=("rating", "mean"), review_count=("review_id", "count"), positive_share=("is_positive", "mean"))
        .sort_values(["positive_share", "avg_rating", "review_count"], ascending=False)
        .head(top_n)
        .reset_index()
    )
    stats["positive_share"] = (stats["positive_share"] * 100).round(2)
    stats["avg_rating"] = stats["avg_rating"].round(2)
    return stats


def build_student_report(
    df: pd.DataFrame,
    daily_counts: pd.DataFrame,
    model_metrics: pd.DataFrame,
    output_path: Path | str = "/Users/andrey/Desktop/pr10/student_report.png",
) -> Path:
    output_path = Path(output_path)
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle("ML-продукт: аналитика отзывов интернет-магазина", fontsize=16)

    df["rating"].plot(kind="hist", bins=5, ax=axes[0, 0], color="#2E86AB", edgecolor="black")
    axes[0, 0].set_title("Распределение оценок")
    axes[0, 0].set_xlabel("Оценка")

    if not daily_counts.empty:
        axes[0, 1].plot(daily_counts["order_date"], daily_counts["review_count"], marker="o", color="#F18F01")
        axes[0, 1].set_title("Динамика отзывов по дням")
        axes[0, 1].tick_params(axis="x", rotation=45)

    product_stats = top_products_by_positive_share(df)
    axes[1, 0].bar(product_stats["product"], product_stats["positive_share"], color="#6A994E")
    axes[1, 0].set_title("Топ товаров по доле позитива")
    axes[1, 0].tick_params(axis="x", rotation=35)
    axes[1, 0].set_ylabel("% позитивных")

    negative_text = " ".join(df.loc[df["sentiment"] == "negative", "review_text"].astype(str))
    if WordCloud is not None and negative_text.strip():
        wc = WordCloud(width=900, height=500, background_color="white", colormap="Reds").generate(negative_text)
        axes[1, 1].imshow(wc, interpolation="bilinear")
        axes[1, 1].set_title("Облако слов по негативным отзывам")
        axes[1, 1].axis("off")
    else:
        top_words = top_negative_words(df, top_n=10)
        axes[1, 1].bar([w for w, _ in top_words], [c for _, c in top_words], color="#BC4749")
        axes[1, 1].set_title("Топ слов по негативным отзывам")
        axes[1, 1].tick_params(axis="x", rotation=35)

    metrics_text = model_metrics.to_string(index=False)
    fig.text(0.5, 0.02, metrics_text, ha="center", va="bottom", family="monospace", fontsize=9)
    plt.tight_layout(rect=(0, 0.06, 1, 0.96))
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path
