"""Đọc, kiểm tra và chia dữ liệu dùng chung; không huấn luyện mô hình."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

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
        # Chấp nhận cấu hình cũ đã kiểm chứng cùng dữ liệu; thay hash mã nguồn
        # bằng phiên bản quy tắc để thay đổi comment không làm mất split.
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


def metrics(y, pred, task):
    if task == "category":
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
        return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
                "precision_macro": p, "recall_macro": r, "f1_macro": f,
                "f1_weighted": precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)[2]}
    mse = mean_squared_error(y, pred)
    return {"mae": mean_absolute_error(y, pred), "mse": mse, "rmse": np.sqrt(mse), "r2": r2_score(y, pred)}


def cv_folds(train, max_rows=10000):
    """Cùng 5 fold phân tầng tuyến/hạng trên mẫu con Train cố định."""
    strata = train.source_city + "|" + train.destination_city + "|" + train["class"]
    selected, _ = train_test_split(train, train_size=min(max_rows, len(train)-1),
                                    stratify=strata, random_state=SEED)
    selected = selected.reset_index(drop=True)
    labels = selected.source_city + "|" + selected.destination_city + "|" + selected["class"]
    return selected, list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(selected, labels))


def cross_validate_pipeline(pipeline, task, selected, folds, fit_model=None):
    from sklearn.base import clone
    scores = []
    for a, b in folds:
        tr, va = selected.iloc[a], selected.iloc[b]
        if task == "category":
            thresholds = FareThresholds().fit(tr)
            ytr = thresholds.transform(tr)[0]
            yva = thresholds.transform(va)[0]
        else:
            ytr, yva = tr[task], va[task]
        model = clone(pipeline)
        if fit_model is None:
            model.fit(tr[FEATURES], ytr)
        else:
            fit_model(model, tr[FEATURES], ytr)
        result = metrics(yva, model.predict(va[FEATURES]), task)
        scores.append(result["f1_macro"] if task == "category" else result["rmse"])
    return scores


def evaluate_candidates(data, algorithm, candidates, task, fit_model):
    """So sánh cấu hình bằng CV Train, rồi đánh giá cấu hình chọn trên Validation."""
    import time
    train, validation = data["train"], data["validation"]
    selected, folds = cv_folds(train)
    records = []
    best = None
    for name, pipeline in candidates:
        started = time.perf_counter()
        scores = cross_validate_pipeline(pipeline, task, selected, folds, fit_model)
        mean = float(np.mean(scores))
        records.append({"algorithm": algorithm, "task": task, "configuration": name,
                        "scores": scores, "mean": mean, "std": float(np.std(scores)),
                        "seconds": time.perf_counter() - started})
        if best is None or (mean > best[0] if task == "category" else mean < best[0]):
            best = (mean, name, pipeline, scores)
        print(algorithm, task, name, "CV:", round(mean, 4), flush=True)
    ytrain = FareThresholds().fit(train).transform(train)[0] if task == "category" else train[task]
    yval = FareThresholds().fit(train).transform(validation)[0] if task == "category" else validation[task]
    # Đánh giá cấu hình mặc định và cấu hình được chọn trên cùng Validation.
    evaluated = []
    for name, pipeline in [candidates[0], (best[1], best[2])]:
        start = time.perf_counter()
        fit_model(pipeline, train[FEATURES], ytrain)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        prediction = pipeline.predict(validation[FEATURES])
        predict_seconds = time.perf_counter() - start
        indices = np.random.RandomState(SEED).choice(len(train), min(2000, len(train)), replace=False)
        train_sample = train.iloc[indices]
        y_sample = np.asarray(ytrain)[indices]
        evaluated.append((pipeline, metrics(y_sample, pipeline.predict(train_sample[FEATURES]), task),
                          metrics(yval, prediction, task), fit_seconds, predict_seconds))
    pipeline, train_metrics, val_metrics, fit_seconds, predict_seconds = evaluated[-1]
    return {"algorithm": algorithm, "task": task, "model": pipeline, "config": best[1],
            "train_metrics": train_metrics, "validation_metrics": val_metrics,
            "default_metrics": evaluated[0][2], "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds, "cv_scores": best[3], "search": records}


def main():
    configure_console()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    raw = pd.read_csv(DATA)
    clean = load_data()
    print("Kích thước gốc/sau làm sạch:", raw.shape, clean.shape)
    print("Thiếu:", raw.isna().sum().to_dict())
    print("Trùng toàn bộ / bỏ chỉ mục:", raw.duplicated().sum(),
          raw.drop(columns=["Unnamed: 0"], errors="ignore").duplicated().sum())
    print("Trùng sau bỏ chỉ mục và mã chuyến:", raw.drop(columns=["Unnamed: 0", "flight"], errors="ignore").duplicated().sum())
    print("Trùng bảy đặc trưng:", clean.duplicated(FEATURES).sum())
    ambiguous = clean.groupby(FEATURES, observed=True)[["price", "duration"]].nunique().gt(1).any(axis=1).sum()
    print("Nhóm đầu vào có giá hoặc thời lượng khác nhau:", ambiguous)
    print("Thống kê:", clean[["price", "duration", "days_left"]].describe().to_string())
    data = prepare_data()
    print("Chia tập:", {k: len(v) for k, v in data.items()})
    threshold = FareThresholds().fit(data["train"])
    print("Nhãn Train:", pd.Series(threshold.transform(data["train"])[0]).value_counts().to_dict())
    print("Số cột sau mã hóa:", make_preprocessor().fit_transform(data["train"][FEATURES]).shape[1])
    figures = RESULTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    dev = pd.concat([data["train"], data["validation"]])
    iqr_records = []
    for label, subset in [("development", dev)] + list(dev.groupby("class", observed=True)):
        for column in ("price", "duration", "days_left"):
            q1, median, q3 = subset[column].quantile([.25, .5, .75])
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((subset[column] < low) | (subset[column] > high)).sum())
            iqr_records.append({"group": label, "column": column, "q1": q1, "median": median,
                                "q3": q3, "iqr": iqr, "lower": low, "upper": high,
                                "count": count, "fraction": count / len(subset)})
    pd.DataFrame(iqr_records).to_csv(RESULTS / "data_quality.csv", index=False)
    print("IQR dùng để mô tả, không loại ngoại lệ hợp lệ:", flush=True)
    print(pd.DataFrame(iqr_records).to_string(index=False), flush=True)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].hist(dev.price, bins=50); ax[0, 0].set(title="Phân phối giá", xlabel="Giá (INR)", ylabel="Số chuyến")
    ax[0, 1].hist(dev.duration, bins=50); ax[0, 1].set(title="Phân phối thời lượng", xlabel="Giờ", ylabel="Số chuyến")
    dev.groupby("airline").price.median().plot.bar(ax=ax[1, 0], title="Giá trung vị theo hãng")
    dev.groupby("stops").duration.median().plot.bar(ax=ax[1, 1], title="Thời lượng trung vị theo điểm dừng")
    ax[1, 0].set_ylabel("Giá (INR)"); ax[1, 1].set_ylabel("Giờ")
    fig.tight_layout(); fig.savefig(figures / "eda.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    dev.groupby("class", observed=True).price.median().plot.bar(ax=ax[0, 0])
    ax[0, 0].set(title="Giá trung vị theo hạng", xlabel="Hạng vé", ylabel="INR")
    dev.groupby("days_left", observed=True).price.median().plot(ax=ax[0, 1])
    ax[0, 1].set(title="Giá trung vị theo ngày đặt trước", xlabel="Ngày", ylabel="INR")
    pd.Series(threshold.transform(dev)[0]).value_counts().plot.bar(ax=ax[1, 0])
    ax[1, 0].set(title="Phân phối mức giá", xlabel="Mức giá", ylabel="Số chuyến")
    ax[1, 1].scatter(dev.duration.iloc[::10], dev.price.iloc[::10], s=3, alpha=.2)
    ax[1, 1].set(title="Giá và thời lượng", xlabel="Thời lượng (giờ)", ylabel="Giá (INR)")
    fig.tight_layout(); fig.savefig(figures / "eda_groups.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
