from __future__ import annotations

from pathlib import Path
import sqlite3

import pandas as pd


DB_PATH = Path("/Users/andrey/Desktop/pr10/data/reviews.db")


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path, check_same_thread=False)


def init_db(db_path: Path | str = DB_PATH) -> None:
    conn = get_connection(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            product TEXT NOT NULL,
            rating INTEGER NOT NULL,
            review_text TEXT NOT NULL,
            predicted_sentiment TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def add_review(
    user_id: str,
    product: str,
    rating: int,
    review_text: str,
    predicted_sentiment: str,
    created_at: str,
    db_path: Path | str = DB_PATH,
) -> None:
    conn = get_connection(db_path)
    conn.execute(
        """
        INSERT INTO user_reviews (user_id, product, rating, review_text, predicted_sentiment, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, product, rating, review_text, predicted_sentiment, created_at),
    )
    conn.commit()
    conn.close()


def fetch_user_reviews(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM user_reviews ORDER BY created_at DESC", conn)
    finally:
        conn.close()
    return df

