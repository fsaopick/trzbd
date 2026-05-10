from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


RAW_DATA_PATH = Path("/Users/andrey/Downloads/ecommerce_dataset_2000.csv")
PREPARED_DATA_PATH = Path("/Users/andrey/Desktop/pr10/data/prepared_reviews.csv")


POSITIVE_WORDS = [
    "отличный",
    "удобный",
    "качественный",
    "быстрый",
    "надежный",
    "прекрасный",
    "доволен",
    "рекомендую",
    "супер",
    "понравился",
]

NEGATIVE_WORDS = [
    "ужасный",
    "медленный",
    "хрупкий",
    "разочарован",
    "неудобный",
    "не рекомендую",
    "брак",
    "плохо",
    "сломался",
    "расстроен",
]

NEUTRAL_WORDS = [
    "нормальный",
    "обычный",
    "средний",
    "стандартный",
    "приемлемый",
]

POSITIVE_DETAILS = [
    "упаковка была аккуратной",
    "доставка пришла вовремя",
    "товар соответствует описанию",
    "пользоваться удобно каждый день",
    "качество сборки приятно удивило",
]

NEGATIVE_DETAILS = [
    "коробка пришла мятой",
    "ожидал более высокое качество",
    "материалы кажутся дешевыми",
    "в работе заметны недостатки",
    "есть ощущение переплаты",
]

FIRST_NAMES = [
    "Алексей",
    "Мария",
    "Дмитрий",
    "Анна",
    "Илья",
    "Ольга",
    "Сергей",
    "Екатерина",
    "Никита",
    "Виктория",
]

LAST_NAMES = [
    "Иванов",
    "Петров",
    "Смирнова",
    "Кузнецов",
    "Волкова",
    "Орлова",
    "Соколов",
    "Морозова",
    "Федоров",
    "Попова",
]


@dataclass
class PreparedData:
    dataframe: pd.DataFrame
    binary_df: pd.DataFrame


def _stable_seed(*parts: object) -> int:
    raw = "|".join(map(str, parts)).encode("utf-8")
    return int(hashlib.md5(raw).hexdigest()[:8], 16)


def _generate_name(user_id: str) -> str:
    idx = _stable_seed(user_id)
    return f"{FIRST_NAMES[idx % len(FIRST_NAMES)]} {LAST_NAMES[(idx // 7) % len(LAST_NAMES)]}"


def _generate_phone(user_id: str) -> str:
    seed = _stable_seed(user_id, "phone")
    tail = str(10_000_000 + seed % 89_999_999)
    return f"+79{tail}"


def _sentiment_from_rating(rating: float) -> str:
    if rating >= 4:
        return "positive"
    if rating <= 2:
        return "negative"
    return "neutral"


def _text_from_row(row: pd.Series) -> str:
    rating = float(row["rating"])
    sentiment = _sentiment_from_rating(rating)
    product = row["product"]
    category = row["category"]
    country = row["country"]
    payment = row["payment_method"]
    quantity = int(row["quantity"])
    price = float(row["price"])
    order_date = pd.to_datetime(row["order_date"]).strftime("%d.%m.%Y")
    seed = _stable_seed(row["order_id"], row["user_id"], product, rating)
    rng = np.random.default_rng(seed)
    pos_detail = POSITIVE_DETAILS[(seed // 3) % len(POSITIVE_DETAILS)]
    neg_detail = NEGATIVE_DETAILS[(seed // 5) % len(NEGATIVE_DETAILS)]

    if sentiment == "positive":
        adjective = POSITIVE_WORDS[seed % len(POSITIVE_WORDS)]
        templates = [
            f"{product} оказался {adjective}, качество порадовало. Заказ от {order_date} пришел вовремя, покупкой доволен.",
            f"Покупал {product} в категории {category}. Товар {adjective}, цена {price:.0f} оправдана, рекомендую.",
            f"Очень понравился {product}: {adjective} и удобный в использовании. Доставка в {country} была аккуратной.",
            f"{product} оставил хорошее впечатление. Оплата через {payment} прошла быстро, заказ из {quantity} шт. без проблем.",
            f"В целом {product} понравился, {pos_detail}. Из минусов только то, что {neg_detail}.",
            f"{product} хороший и {adjective}. Были небольшие сомнения, но {pos_detail}, поэтому впечатление осталось позитивное.",
        ]
    elif sentiment == "negative":
        adjective = NEGATIVE_WORDS[seed % len(NEGATIVE_WORDS)]
        templates = [
            f"{product} разочаровал: товар {adjective}, ожидал большего. Заказ от {order_date} не оправдал цену {price:.0f}.",
            f"После покупки {product} остался недоволен. Качество {adjective}, доставку в {country} оцениваю плохо.",
            f"{product} из категории {category} не понравился. Оплата через {payment} прошла нормально, но сам товар {adjective}.",
            f"Получил {quantity} шт. {product}, но впечатление слабое: {adjective}, пользоваться неудобно, не рекомендую.",
            f"У {product} есть плюсы, например {pos_detail}, но в целом товар {adjective} и {neg_detail}.",
            f"Сначала {product} показался нормальным, однако потом стало ясно, что он {adjective}. В итоге {neg_detail}.",
        ]
    else:
        adjective = NEUTRAL_WORDS[seed % len(NEUTRAL_WORDS)]
        templates = [
            f"{product} оказался {adjective}. За свои деньги товар обычный, без ярких плюсов и минусов.",
            f"Покупка {product} прошла спокойно. Товар {adjective}, доставка в {country} стандартная.",
            f"{product} в целом нормальный. Оплата через {payment} удобная, но сам товар оставил среднее впечатление.",
            f"Заказал {product} в категории {category}. Качество {adjective}, пользоваться можно, эмоции нейтральные.",
        ]
    text = str(rng.choice(templates))
    if sentiment in {"positive", "negative"} and rng.random() < 0.18:
        text += f" При этом мнение смешанное, потому что {'есть и плюсы' if sentiment == 'negative' else 'некоторые мелочи раздражают'}."
    return text


def load_and_prepare_data(
    raw_path: Path | str = RAW_DATA_PATH,
    prepared_path: Path | str = PREPARED_DATA_PATH,
    force_rebuild: bool = False,
) -> PreparedData:
    raw_path = Path(raw_path)
    prepared_path = Path(prepared_path)
    prepared_path.parent.mkdir(parents=True, exist_ok=True)

    if prepared_path.exists() and not force_rebuild:
        df = pd.read_csv(prepared_path, parse_dates=["order_date"])
    else:
        df = pd.read_csv(raw_path)
        df["rating"] = df["rating"].fillna(df["rating"].median()).round().clip(1, 5)
        df["price"] = df["price"].fillna(df["price"].median())
        df["country"] = df["country"].fillna("Unknown")
        df["payment_method"] = df["payment_method"].fillna("Unknown")
        df["order_date"] = pd.to_datetime(df["order_date"])
        df["review_text"] = df.apply(_text_from_row, axis=1)
        df["user_name"] = df["user_id"].apply(_generate_name)
        df["phone"] = df["user_id"].apply(_generate_phone)
        df["sentiment"] = df["rating"].apply(_sentiment_from_rating)
        df["sentiment_binary"] = df["sentiment"].map({"negative": 0, "positive": 1})
        df["review_id"] = np.arange(1, len(df) + 1)
        df.to_csv(prepared_path, index=False)

    binary_df = df[df["sentiment_binary"].notna()].copy()
    binary_df["sentiment_binary"] = binary_df["sentiment_binary"].astype(int)
    return PreparedData(dataframe=df, binary_df=binary_df)
