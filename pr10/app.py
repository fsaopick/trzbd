from __future__ import annotations

from datetime import datetime
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st
import matplotlib.pyplot as plt
try:
    from wordcloud import WordCloud
except Exception:
    WordCloud = None

from ml_product.data_utils import load_and_prepare_data
from ml_product.database import add_review, fetch_user_reviews, init_db
from ml_product.logging_utils import log_action, read_logs_as_dataframe, setup_logging
from ml_product.ml import predict_sentiment, train_and_compare_models
from ml_product.privacy import mask_name, mask_phone
from ml_product.recommender import recommend_for_user
from ml_product.reporting import build_student_report, top_negative_words, top_products_by_positive_share


st.set_page_config(page_title="Анализ отзывов магазина", page_icon="🛒", layout="wide")
ADMIN_CODE = "admin123"


@st.cache_data(show_spinner=False)
def get_data():
    return load_and_prepare_data()


@st.cache_resource(show_spinner=True)
def get_artifacts():
    prepared = get_data()
    return train_and_compare_models(prepared.binary_df)


def ensure_user_id() -> str:
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = f"session_{uuid.uuid4().hex[:10]}"
    return st.session_state["user_id"]


def sentiment_to_ru(value: str) -> str:
    mapping = {
        "positive": "Позитивный",
        "negative": "Негативный",
        "neutral": "Нейтральный",
    }
    return mapping.get(str(value), str(value))


def rename_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.copy()
    renamed["stage"] = renamed["stage"].map(
        {"before_tuning": "До подбора", "after_tuning": "После подбора"}
    )


def format_model_name(name: str) -> str:
    mapping = {
        "LogisticRegression": "Логистическая регрессия",
        "RandomForest": "Случайный лес",
        "MLPClassifier": "Нейросеть MLP",
        "XGBoost": "XGBoost",
        "CatBoost": "CatBoost",
    }
    return mapping.get(str(name), str(name))


def format_runtime_name(value: str) -> str:
    if str(value).startswith("fallback:"):
        return "Резервная реализация"
    return "Основная реализация"
    return renamed.rename(
        columns={
            "model": "Модель",
            "stage": "Этап",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "roc_auc": "ROC-AUC",
            "params": "Параметры",
            "implementation": "Реализация",
        }
    )


def prepare_runtime_df(df: pd.DataFrame, user_reviews: pd.DataFrame) -> pd.DataFrame:
    if user_reviews.empty:
        return df.copy()

    extra = user_reviews.copy()
    extra["order_date"] = pd.to_datetime(extra["created_at"])
    extra["sentiment"] = extra["predicted_sentiment"].fillna("neutral")
    extra["sentiment_binary"] = extra["sentiment"].map({"negative": 0, "positive": 1})
    extra["review_id"] = range(int(df["review_id"].max()) + 1, int(df["review_id"].max()) + 1 + len(extra))
    extra["category"] = "User Review"
    extra["price"] = None
    extra["quantity"] = 1
    extra["country"] = "Unknown"
    extra["payment_method"] = "Unknown"
    extra["order_id"] = [f"USER_{i}" for i in extra["id"]]
    extra["user_name"] = extra["user_id"]
    extra["phone"] = ""
    extra = extra[df.columns]
    return pd.concat([df, extra], ignore_index=True)


def build_daily_counts(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby(df["order_date"].dt.date)
        .size()
        .reset_index(name="review_count")
        .rename(columns={"order_date": "date"})
    )
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


def render_overview(df: pd.DataFrame, user_id: str) -> None:
    st.title("Система анализа отзывов интернет-магазина")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Всего отзывов", int(df.shape[0]))
    col2.metric("Товаров", int(df["product"].nunique()))
    col3.metric("Пользователей", int(df["user_id"].nunique()))
    col4.metric("Ваш ID", user_id)

    sentiment_stats = df["sentiment"].value_counts()
    cols = st.columns(3)
    cols[0].metric("Позитивных", int(sentiment_stats.get("positive", 0)))
    cols[1].metric("Негативных", int(sentiment_stats.get("negative", 0)))
    cols[2].metric("Нейтральных", int(sentiment_stats.get("neutral", 0)))

    stats_df = top_products_by_positive_share(df)
    neg_words = top_negative_words(df)

    left, right = st.columns([1.1, 0.9])
    with left:
        st.subheader("Топ товаров по доле позитива")
        st.dataframe(
            stats_df.rename(
                columns={
                    "product": "Товар",
                    "avg_rating": "Средний рейтинг",
                    "review_count": "Количество отзывов",
                    "positive_share": "Доля позитива, %",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    with right:
        st.subheader("5 частых слов в негативных отзывах")
        st.dataframe(
            pd.DataFrame(neg_words, columns=["Слово", "Количество"]),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Последние 5 отзывов")
    last_reviews = (
        df[["order_date", "product", "rating", "sentiment", "review_text"]]
        .sort_values("order_date", ascending=False)
        .head(5)
        .copy()
    )
    last_reviews["sentiment"] = last_reviews["sentiment"].map(sentiment_to_ru)
    st.dataframe(
        last_reviews.rename(
            columns={
                "order_date": "Дата",
                "product": "Товар",
                "rating": "Оценка",
                "sentiment": "Тональность",
                "review_text": "Текст отзыва",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    log_action(user_id, "open_overview", "success")


def render_review_form(df: pd.DataFrame, user_id: str) -> None:
    st.header("Оставить отзыв")
    artifacts = get_artifacts()

    with st.form("review_form"):
        product = st.selectbox("Товар", sorted(df["product"].unique()))
        rating = st.slider("Оценка", 1, 5, 5)
        review_text = st.text_area("Текст отзыва", height=160, placeholder="Опишите впечатление о товаре...")
        submitted = st.form_submit_button("Сохранить отзыв и определить тональность")

    if submitted and review_text.strip():
        label, confidence = predict_sentiment(review_text, artifacts)
        add_review(
            user_id=user_id,
            product=product,
            rating=rating,
            review_text=review_text.strip(),
            predicted_sentiment=label,
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        st.success(
            f"Отзыв сохранён. Предсказанная тональность: {sentiment_to_ru(label)} ({confidence}%)."
        )
        log_action(user_id, "submit_review", f"{label}:{confidence}")
    elif submitted:
        st.warning("Введите текст отзыва.")
        log_action(user_id, "submit_review", "empty_text")


def render_recommendations(df: pd.DataFrame, user_reviews: pd.DataFrame, user_id: str) -> None:
    st.header("Персональные рекомендации")
    recs = recommend_for_user(user_id, df, user_reviews, top_n=5)
    st.dataframe(
        recs.rename(
            columns={
                "product": "Товар",
                "predicted_rating": "Прогноз рейтинга",
                "count": "Число похожих оценок",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    log_action(user_id, "view_recommendations", "success")


def render_visuals(df: pd.DataFrame, user_id: str) -> None:
    st.header("Графики")
    st.caption("Аналитика строится по всем отзывам: из исходного датасета и по отзывам, которые были добавлены через форму.")
    daily_counts = build_daily_counts(df)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x="rating", nbins=5, title="Распределение оценок", color_discrete_sequence=["#1d3557"])
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.line(daily_counts, x="date", y="review_count", markers=True, title="Динамика отзывов по дням")
        fig.update_layout(xaxis_title="Дата", yaxis_title="Количество отзывов")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Облако слов")
    negative_text = " ".join(df.loc[df["sentiment"] == "negative", "review_text"].astype(str))
    if WordCloud is not None and negative_text.strip():
        fig_wc, ax = plt.subplots(figsize=(10, 4))
        ax.imshow(WordCloud(width=1000, height=400, background_color="white", colormap="Reds").generate(negative_text))
        ax.axis("off")
        st.pyplot(fig_wc)
        plt.close(fig_wc)
        st.caption("Облако строится по словам из негативных отзывов: чем слово больше, тем чаще оно встречается.")
    else:
        top_words = pd.DataFrame(top_negative_words(df, top_n=10), columns=["word", "count"])
        fig = px.bar(top_words, x="word", y="count", title="Топ слов по негативным отзывам")
        st.plotly_chart(fig, use_container_width=True)

    forecast = get_artifacts().ts_forecast.dropna(subset=["predicted"])
    if not forecast.empty:
        st.subheader("Прогноз количества отзывов")
        fig = px.bar(
            forecast.tail(3).assign(actual=lambda x: x["review_count"].astype(float)),
            x="order_date",
            y=["actual", "predicted"],
            barmode="group",
            title="Факт и прогноз на последние 3 дня",
        )
        fig.update_layout(xaxis_title="Дата", yaxis_title="Количество отзывов", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    log_action(user_id, "view_visuals", "success")


def render_product_stats(df: pd.DataFrame, user_id: str) -> None:
    st.header("Статистика по товарам")
    daily_counts = build_daily_counts(df)
    product_stats = (
        df.groupby("product")
        .agg(avg_rating=("rating", "mean"), review_count=("review_id", "count"), positive_share=("sentiment", lambda s: (s == "positive").mean() * 100))
        .reset_index()
        .sort_values(["avg_rating", "review_count"], ascending=False)
    )
    st.dataframe(
        product_stats.round(2).rename(
            columns={
                "product": "Товар",
                "avg_rating": "Средний рейтинг",
                "review_count": "Количество отзывов",
                "positive_share": "Доля позитива, %",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    fig = px.bar(
        product_stats.sort_values("review_count", ascending=False),
        x="product",
        y="avg_rating",
        color="positive_share",
        title="Средний рейтинг и доля позитива",
        labels={"product": "Товар", "avg_rating": "Средний рейтинг", "positive_share": "Доля позитива, %"},
    )
    st.plotly_chart(fig, use_container_width=True)

    report_path = build_student_report(df, daily_counts.rename(columns={"date": "order_date"}), get_artifacts().classifier_results)
    st.info(f"Отчёт сохранён в файл: {report_path}")
    log_action(user_id, "view_product_stats", "success")


def render_model_page(user_id: str) -> None:
    st.header("Сравнение моделей")
    artifacts = get_artifacts()
    st.write(f"Векторизация отзывов: **{artifacts.embedding_name}**")
    st.caption("Сначала каждая модель обучается с параметрами по умолчанию, затем для неё подбираются лучшие параметры через GridSearchCV.")

    results = artifacts.classifier_results.copy()
    results["model"] = results["model"].map(format_model_name)
    results["implementation"] = results["implementation"].map(format_runtime_name)

    after_df = results[results["stage"] == "after_tuning"].copy().sort_values("f1", ascending=False)
    before_df = results[results["stage"] == "before_tuning"].copy().sort_values("f1", ascending=False)

    best_row = after_df.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Лучшая модель", best_row["model"])
    c2.metric("Лучший F1", round(float(best_row["f1"]), 4))
    c3.metric("Лучший Accuracy", round(float(best_row["accuracy"]), 4))

    st.subheader("Результаты после подбора гиперпараметров")
    after_show = after_df[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "implementation"]].rename(
        columns={
            "model": "Модель",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "roc_auc": "ROC-AUC",
            "implementation": "Режим работы",
        }
    )
    st.dataframe(after_show, use_container_width=True, hide_index=True)

    fig_bar = px.bar(
        after_df,
        x="model",
        y="f1",
        color="model",
        title="Сравнение моделей по F1 после подбора",
        labels={"model": "Модель", "f1": "F1"},
    )
    fig_bar.update_layout(showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

    with st.expander("Показать сравнение до и после подбора"):
        compare_df = results.copy()
        compare_df["stage"] = compare_df["stage"].map({"before_tuning": "До подбора", "after_tuning": "После подбора"})
        st.dataframe(
            compare_df.rename(
                columns={
                    "model": "Модель",
                    "stage": "Этап",
                    "accuracy": "Accuracy",
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1": "F1",
                    "roc_auc": "ROC-AUC",
                    "params": "Параметры",
                    "implementation": "Режим работы",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    roc_rows = []
    for model_name, roc_df in artifacts.roc_curves.items():
        df_curve = roc_df.copy()
        df_curve["model"] = format_model_name(model_name)
        roc_rows.append(df_curve)
    if roc_rows:
        roc_all = pd.concat(roc_rows, ignore_index=True)
        fig = px.line(roc_all, x="fpr", y="tpr", color="model", title="ROC-кривые после подбора гиперпараметров")
        fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", legend_title_text="Модель")
        st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Лучшая модель по F1: {format_model_name(artifacts.sentiment_model_name)}")
    log_action(user_id, "view_models", "success")


def render_clusters(user_id: str) -> None:
    st.header("Кластеризация отзывов")
    artifacts = get_artifacts()
    st.caption("Кластеризация объединяет похожие отзывы в группы. Это помогает понять, какие типы мнений чаще всего встречаются.")
    method_options = {"KMeans": "kmeans_cluster", "DBSCAN": "dbscan_cluster"}
    method_label = st.radio("Метод кластеризации", list(method_options.keys()), horizontal=True)
    method = method_options[method_label]
    label = method_label
    cluster_df = artifacts.clustering_df.copy()
    cluster_df["sentiment"] = cluster_df["sentiment"].map(sentiment_to_ru)
    cluster_df["cluster_text"] = cluster_df[method].astype(str)
    fig = px.scatter(
        cluster_df,
        x="x",
        y="y",
        color="cluster_text",
        hover_data=["product", "rating", "sentiment"],
        title=f"Кластеры отзывов: {label}",
    )
    fig.update_layout(xaxis_title="Компонента 1", yaxis_title="Компонента 2", legend_title_text="Кластер")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Информация по кластерам")
    summary_df = artifacts.cluster_summary[artifacts.cluster_summary["method"] == label].copy()
    st.dataframe(
        summary_df.rename(
            columns={
                "method": "Метод",
                "cluster": "Кластер",
                "size": "Размер",
                "positive_share": "Доля позитива, %",
                "top_words": "Топ слов",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    cluster_id = st.selectbox("Выберите кластер для просмотра примеров", sorted(cluster_df[method].unique()))
    selected_summary = summary_df[summary_df["cluster"] == cluster_id]
    if not selected_summary.empty:
        row = selected_summary.iloc[0]
        st.info(
            f"Кластер {cluster_id}: отзывов {int(row['size'])}, доля позитивных {row['positive_share']}%. "
            f"Частые слова: {row['top_words']}"
        )

    examples = cluster_df.loc[cluster_df[method] == cluster_id, ["product", "rating", "sentiment", "review_text"]].head(5)
    st.dataframe(
        examples.rename(columns={"product": "Товар", "rating": "Оценка", "sentiment": "Тональность", "review_text": "Текст отзыва"}),
        use_container_width=True,
        hide_index=True,
    )
    log_action(user_id, "view_clusters", "success")


def render_privacy(df: pd.DataFrame, user_id: str) -> None:
    st.header("Защита персональных данных")
    protected = df[["user_name", "phone", "product", "rating"]].head(15).copy()
    protected["user_name"] = protected["user_name"].apply(mask_name)
    protected["phone"] = protected["phone"].apply(mask_phone)
    st.dataframe(
        protected.rename(
            columns={
                "user_name": "Имя",
                "phone": "Телефон",
                "product": "Товар",
                "rating": "Оценка",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    log_action(user_id, "view_privacy", "success")


def render_admin(user_id: str) -> None:
    st.header("Последние 50 записей app.log")
    st.caption(f"Код администратора: {ADMIN_CODE}")
    with st.form("admin_logs_form"):
        admin_code = st.text_input("Введите код администратора", type="password")
        submitted = st.form_submit_button("Открыть логи")

    if submitted:
        if admin_code.strip() == ADMIN_CODE:
            logs_df = read_logs_as_dataframe()
            if logs_df.empty:
                st.info("Лог-файл пока пуст.")
            else:
                st.dataframe(
                    logs_df.rename(
                        columns={
                            "time": "Время",
                            "user_id": "Пользователь",
                            "action": "Действие",
                            "result": "Результат",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            log_action(user_id, "view_logs", "success")
        else:
            st.error("Неверный код администратора.")
            log_action(user_id, "view_logs", "denied")
    else:
        st.info("Введите код и нажмите кнопку, чтобы открыть последние записи журнала.")


def main() -> None:
    setup_logging()
    init_db()
    prepared = get_data()
    base_df = prepared.dataframe
    user_reviews = fetch_user_reviews()
    df = prepare_runtime_df(base_df, user_reviews)
    user_id = ensure_user_id()

    page = st.sidebar.radio(
        "Функции",
        [
            "Главная",
            "Новый отзыв",
            "Рекомендации",
            "Графики",
            "Товары",
            "Модели",
            "Кластеры",
            "ПДн",
            "Логи",
        ],
    )
    st.sidebar.success(f"Текущий пользователь: {user_id}")

    if page == "Главная":
        render_overview(df, user_id)
    elif page == "Новый отзыв":
        render_review_form(df, user_id)
    elif page == "Рекомендации":
        render_recommendations(base_df, user_reviews, user_id)
    elif page == "Графики":
        render_visuals(df, user_id)
    elif page == "Товары":
        render_product_stats(df, user_id)
    elif page == "Модели":
        render_model_page(user_id)
    elif page == "Кластеры":
        render_clusters(user_id)
    elif page == "ПДн":
        render_privacy(df, user_id)
    elif page == "Логи":
        render_admin(user_id)


if __name__ == "__main__":
    main()
