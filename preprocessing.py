"""Đọc và làm sạch dữ liệu dùng chung; không huấn luyện mô hình."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Clean_Dataset.csv"
RESULTS = ROOT / "results"
FEATURES = ["airline", "source_city", "destination_city", "departure_time", "stops", "class", "days_left"]
GROUP = ["source_city", "destination_city", "class"]
SEED = 42
SAMPLE_SIZE = 30000
CONFIRMATION_SIZE = 4500
CLEANING_VERSION = "finite-positive-price-duration-nonnegative-days-distinct-cities-v2"


def configure_console():
    """Cho phép hiển thị tiếng Việt trên Windows khi stdout dùng mã cũ."""
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def load_data():
    frame = pd.read_csv(DATA)
    required = FEATURES + ["flight", "price", "duration"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Thiếu cột: {sorted(missing)}")
    frame["row_id"] = np.arange(len(frame))
    for col in ["price", "duration", "days_left"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    valid = frame[required].notna().all(axis=1)
    valid &= (frame.price > 0) & (frame.duration > 0) & (frame.days_left >= 0)
    valid &= np.isfinite(frame[["price", "duration", "days_left"]]).all(axis=1)
    valid &= frame.source_city != frame.destination_city
    return frame.loc[valid].copy()
