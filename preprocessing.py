"""Đọc, kiểm tra và chia dữ liệu dùng chung; không huấn luyện mô hình."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


class FareThresholds:
    """Phân vị giá tính riêng trên tập huấn luyện; dự phòng theo hạng."""
    def __init__(self, min_samples=30):
        self.min_samples = min_samples

    def fit(self, frame):
        if frame.empty or frame[GROUP].isna().any().any() or not np.isfinite(frame.price).all() or (frame.price <= 0).any():
            raise ValueError("Giá huấn luyện phải dương")
        self.global_ = frame.price.quantile([1/3, 2/3]).tolist()
        self.groups_ = {}
        self.classes_ = {}
        for key, group in frame.groupby(GROUP, observed=True):
            if len(group) >= self.min_samples:
                self.groups_[tuple(key)] = group.price.quantile([1/3, 2/3]).tolist()
        for key, group in frame.groupby("class", observed=True):
            if len(group) >= self.min_samples:
                self.classes_[key] = group.price.quantile([1/3, 2/3]).tolist()
        return self

    def thresholds(self, frame):
        values, sources = [], []
        for source, destination, cabin in frame[GROUP].itertuples(index=False, name=None):
            key = (source, destination, cabin)
            if key in self.groups_:
                values.append(self.groups_[key]); sources.append("route_class")
            elif cabin in self.classes_:
                values.append(self.classes_[cabin]); sources.append("class")
            else:
                values.append(self.global_); sources.append("global")
        return np.asarray(values), np.asarray(sources)

    def transform(self, frame, prices=None):
        prices = np.asarray(frame.price if prices is None else prices, dtype=float)
        if frame[GROUP].isna().any().any() or len(prices) != len(frame) or not np.isfinite(prices).all():
            raise ValueError("Giá không hợp lệ")
        bounds, sources = self.thresholds(frame)
        return np.where(prices < bounds[:, 0], "Cheap",
                        np.where(prices > bounds[:, 1], "Expensive", "Medium")), sources

    def to_dict(self):
        return {"global": self.global_, "classes": self.classes_,
                "groups": [{"source_city": k[0], "destination_city": k[1], "class": k[2],
                            "low": v[0], "high": v[1]} for k, v in self.groups_.items()],
                "min_samples": self.min_samples}


def make_preprocessor(scale=True):
    """Bộ biến đổi được fit lại bên trong từng Pipeline và từng fold."""
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), FEATURES[:-1]),
        ("numeric", StandardScaler() if scale else "passthrough", ["days_left"]),
    ])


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


def prepare_data():
    """Tái dùng split chỉ khi hash dataset và cấu hình khớp."""
    RESULTS.mkdir(exist_ok=True)
    frame = load_data()
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    config = {"sha256": digest, "sample_size": SAMPLE_SIZE, "seed": SEED,
              "features": FEATURES, "cleaning_version": CLEANING_VERSION,
              "confirmation_size": CONFIRMATION_SIZE, "confirmation_seed": SEED}
    split_path, config_path = RESULTS / "split_indices.csv", RESULTS / "split_config.json"
    if split_path.exists() != config_path.exists():
        raise ValueError("Thiếu split hoặc cấu hình tương ứng; không tự tạo lại tập đánh giá.")
    if split_path.exists() and config_path.exists():
        stored = json.loads(config_path.read_text(encoding="utf-8"))
        if "cleaning_sha256" in stored and "cleaning_version" not in stored:
            if len(frame) != len(pd.read_csv(DATA)):
                raise ValueError("Quy tắc làm sạch đã đổi số dòng; cần kiểm tra split cũ.")
            stored.pop("cleaning_sha256")
            stored["cleaning_version"] = CLEANING_VERSION
            if stored == config:
                config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        if stored != config:
            raise ValueError("Dữ liệu hoặc cấu hình split đã đổi; cần xóa split cũ để tạo lại.")
        split = pd.read_csv(split_path)
    else:
        strata = frame["source_city"] + "|" + frame["destination_city"] + "|" + frame["class"]
        sample, _ = train_test_split(frame, train_size=min(SAMPLE_SIZE, len(frame)-1),
                                     stratify=strata, random_state=SEED)
        strata = sample["source_city"] + "|" + sample["destination_city"] + "|" + sample["class"]
        train, rest = train_test_split(sample, test_size=.30, stratify=strata, random_state=SEED)
        strata_rest = rest["source_city"] + "|" + rest["destination_city"] + "|" + rest["class"]
        val, test = train_test_split(rest, test_size=.5, stratify=strata_rest, random_state=SEED)
        split = pd.concat([pd.DataFrame({"row_id": x.row_id, "split": name})
                           for x, name in [(train, "train"), (val, "validation"), (test, "test")]])
        remaining = frame.loc[~frame.row_id.isin(split.row_id)]
        remaining_strata = remaining.source_city + "|" + remaining.destination_city + "|" + remaining["class"]
        confirmation, _ = train_test_split(remaining, train_size=CONFIRMATION_SIZE,
                                            stratify=remaining_strata, random_state=SEED)
        split = pd.concat([split, pd.DataFrame({"row_id": confirmation.row_id, "split": "confirmation"})])
        split.to_csv(split_path, index=False)
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    expected = {"train": 21000, "validation": 4500, "test": 4500, "confirmation": CONFIRMATION_SIZE}
    if split.row_id.duplicated().any() or split.split.value_counts().to_dict() != expected:
        raise ValueError("Split không hợp lệ")
    merged = split.merge(frame, on="row_id", how="left", validate="one_to_one")
    if merged[FEATURES].isna().any().any():
        raise ValueError("Split không tương thích dataset")
    return {name: merged[merged.split == name].reset_index(drop=True)
            for name in ("train", "validation", "test", "confirmation")}
