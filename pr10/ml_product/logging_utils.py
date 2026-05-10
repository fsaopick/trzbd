from __future__ import annotations

from pathlib import Path
from datetime import datetime
import json
import logging
import pandas as pd


LOG_PATH = Path("/Users/andrey/Desktop/pr10/app.log")


def setup_logging(log_path: Path | str = LOG_PATH) -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ml_product")
    if logger.handlers:
        return
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


def log_action(user_id: str, action: str, result: str) -> None:
    setup_logging()
    logging.getLogger("ml_product").info(
        json.dumps(
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "user_id": user_id,
                "action": action,
                "result": result,
            },
            ensure_ascii=False,
        )
    )


def tail_logs(log_path: Path | str = LOG_PATH, n: int = 50) -> list[str]:
    path = Path(log_path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines[-n:]


def read_logs_as_dataframe(log_path: Path | str = LOG_PATH, n: int = 50) -> pd.DataFrame:
    rows = []
    for line in tail_logs(log_path, n=n):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"time": "", "user_id": "", "action": "raw", "result": line})
    if not rows:
        return pd.DataFrame(columns=["time", "user_id", "action", "result"])
    return pd.DataFrame(rows)
