"""Điều phối thí nghiệm, chọn bằng Validation và đánh giá Test một lần."""
import json
import platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import GroupKFold
from preprocessing import (ROOT, DATA, RESULTS, FEATURES, SEED, FareThresholds,
                           prepare_data, metrics, cv_folds, cross_validate_pipeline,
                           main as preprocessing_main)
from linear_regression import train_linear_regression
from knn import train_knn
from decision_tree import train_decision_tree


def duration_feature_experiment(data):
    """Đối chứng tương tác đặc trưng trên Train/CV/Validation, không đổi model."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.tree import DecisionTreeRegressor
    sample, folds = cv_folds(data["train"])
    def add_routes(frame):
        x = frame[FEATURES].copy()
        x["route"] = x.source_city + " → " + x.destination_city
        x["route_stops"] = x["route"] + " | " + x.stops
        return x
    validation = data["validation"]
    rows = []
    for label, extra in [("original", []), ("route_and_stops", ["route", "route_stops"])]:
        categorical = FEATURES[:-1] + extra
        def build():
            preprocess = ColumnTransformer([("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
                                             ("numeric", "passthrough", ["days_left"])])
            return Pipeline([("preprocess", preprocess),
                             ("model", DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=SEED))])
        scores = []
        for a, b in folds:
            model = build().fit(add_routes(sample.iloc[a]), sample.iloc[a].duration)
            pred = model.predict(add_routes(sample.iloc[b]))
            scores.append(metrics(sample.iloc[b].duration, pred, "duration")["rmse"])
        model = build().fit(add_routes(data["train"]), data["train"].duration)
        score = metrics(validation.duration, model.predict(add_routes(validation)), "duration")
        rows.append({"configuration": label, "cv_sample_size": len(sample), "cv_rmse_mean": float(np.mean(scores)),
                     "cv_rmse_std": float(np.std(scores)), "validation_rmse": score["rmse"],
                     "validation_mae": score["mae"]})
    pd.DataFrame(rows).to_csv(RESULTS / "duration_features.csv", index=False)
    print("Đối chứng đặc trưng thời lượng (không dùng để thay model):", rows, flush=True)


def make_report_artifacts():
    """Tạo phân tích báo cáo sau khi cấu hình đã được khóa."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    predictions = pd.read_csv(RESULTS / "test_predictions.csv")
    test = predictions.loc[predictions.partition == "historical_test"].copy()
    # Chọn 13 row_id thật đại diện cả trường hợp tốt và trường hợp sai.
    cases = []
    def choose(mask, reason):
        candidates = test.loc[mask & ~test.row_id.isin([item[0] for item in cases])]
        if not candidates.empty:
            cases.append((int(candidates.iloc[0].row_id), reason))
    for cabin in ("Economy", "Business"):
        choose(test["class"] == cabin, cabin)
    for stops in ("zero", "one", "two_or_more"):
        choose(test.stops == stops, stops)
    for label in ("Cheap", "Medium", "Expensive"):
        choose(test.category_actual == label, label)
    choose(test.duration_actual <= test.duration_actual.quantile(.1), "thời lượng ngắn")
    choose(test.duration_actual >= test.duration_actual.quantile(.9), "thời lượng dài")
    choose(test.duration_error_minutes.abs() >= test.duration_error_minutes.abs().quantile(.99), "sai số lớn")
    choose(test.category_actual != test.category_predicted, "phân loại sai")
    choose(test.category_indirect != test.category_predicted, "hai cách bất đồng")
    labels = dict(cases)
    predictions["demo_case"] = predictions.row_id.map(labels).fillna("")
    predictions.to_csv(RESULTS / "test_predictions.csv", index=False)
    summary = test.groupby("stops", observed=True).duration_error_minutes.agg(
        count="size", mae_minutes=lambda x: np.abs(x).mean(),
        rmse_minutes=lambda x: np.sqrt(np.mean(x**2)),
        median_absolute_error_minutes=lambda x: np.median(np.abs(x))).reset_index()
    summary.to_csv(RESULTS / "duration_by_stops.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(summary.stops, summary.mae_minutes)
    ax[0].set(title="Sai số thời lượng theo điểm dừng", xlabel="Điểm dừng", ylabel="MAE (phút)")
    ConfusionMatrixDisplay.from_predictions(test.category_actual, test.category_predicted,
                                             labels=["Cheap", "Medium", "Expensive"],
                                             normalize="true", ax=ax[1], cmap="Blues", colorbar=False)
    ax[1].set_title("Ma trận nhầm lẫn chuẩn hóa")
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "duration_confusion.png", dpi=200)
    plt.close(fig)
    comparisons = pd.read_csv(RESULTS / "model_comparison.csv")
    cv = pd.read_csv(RESULTS / "cv_results.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for axis, task, col, title in [(ax[0], "price", "validation_rmse", "Giá · RMSE (INR)"),
                                    (ax[1], "duration", "validation_rmse", "Thời lượng · RMSE (giờ)"),
                                    (ax[2], "category", "validation_f1_macro", "Mức giá · Macro F1")]:
        part = comparisons.loc[comparisons.task == task]
        axis.bar(part.algorithm, part[col])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / "model_comparison.png", dpi=200); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    group = cv[cv.method == "GroupKFold flight"]
    for axis, task, unit in zip(axes, ("price", "duration", "category"), ("RMSE (INR)", "RMSE (giờ)", "Macro F1")):
        row = group[group.task == task].iloc[0]
        axis.bar([task], [row["mean"]], yerr=[row["std"]], capsize=5)
        axis.set(title=task, ylabel=unit)
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / "cv_variability.png", dpi=200); plt.close(fig)
    tuning = pd.read_csv(RESULTS / "tuning_results.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for column, (task, unit) in enumerate((("price", "RMSE (INR)"), ("duration", "RMSE (giờ)"),
                                           ("category", "Macro F1"))):
        part = tuning[(tuning.algorithm == "KNN") & (tuning.task == task)].set_index("configuration")
        knn_names = ["k3_uniform", "default", "k7_uniform", "k11_uniform", "k21_uniform", "k31_uniform"]
        axes[0, column].plot([3, 5, 7, 11, 21, 31], [part.loc[name, "mean"] for name in knn_names], marker="o")
        axes[0, column].set(title=f"KNN — {task}", xlabel="K (uniform, Euclidean)", ylabel=unit)
        part = tuning[(tuning.algorithm == "Decision Tree") & (tuning.task == task)].set_index("configuration")
        tree_names = ["depth5_leaf5", "depth8_leaf5", "depth12_leaf5", "depth16_leaf5"]
        axes[1, column].plot([5, 8, 12, 16], [part.loc[name, "mean"] for name in tree_names], marker="o")
        axes[1, column].set(title=f"Cây — {task}", xlabel="Độ sâu (min_samples_leaf=5)", ylabel=unit)
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / "tuning.png", dpi=200); plt.close(fig)
    direct = test.category_predicted == test.category_actual
    indirect = test.category_indirect == test.category_actual
    print("Đối chiếu trực tiếp/gián tiếp:", {"direct_only": int((direct & ~indirect).sum()),
          "indirect_only": int((~direct & indirect).sum()), "both_wrong": int((~direct & ~indirect).sum())})


def main():
    preprocessing_main()
    data = prepare_data()
    train, validation, test, confirmation = (data[k] for k in ("train", "validation", "test", "confirmation"))
    duration_feature_experiment(data)
    print("Bắt đầu tám ứng viên; CV dùng mẫu con Train 10.000 dòng.", flush=True)
    candidates = (train_linear_regression(data) + train_knn(data) + train_decision_tree(data))
    selected = {}
    for task in ("price", "duration", "category"):
        options = [x for x in candidates if x["task"] == task]
        selected[task] = max(options, key=lambda x: x["validation_metrics"]["f1_macro"]) if task == "category" else min(options, key=lambda x: x["validation_metrics"]["rmse"])
    # Thí nghiệm mở rộng: mã chuyến bay không xuất hiện ở cả hai phía một fold.
    group_sample, normal_folds = cv_folds(train)
    group_folds = list(GroupKFold(n_splits=5).split(group_sample, groups=group_sample.flight))
    for fit_idx, val_idx in group_folds:
        assert set(group_sample.iloc[fit_idx].flight).isdisjoint(group_sample.iloc[val_idx].flight)
    def fallback_rates(folds):
        return [float(np.mean(FareThresholds().fit(group_sample.iloc[a])
                              .transform(group_sample.iloc[b])[1] != "route_class"))
                for a, b in folds]
    normal_fallback = fallback_rates(normal_folds)
    group_fallback = fallback_rates(group_folds)
    group_results = {}
    for task, result in selected.items():
        scores = cross_validate_pipeline(result["model"], task, group_sample, group_folds)
        group_results[task] = scores
        print("GroupKFold", task, scores, flush=True)
    # Sau khi khóa lựa chọn, mới đọc nhãn Test để đánh giá cuối.
    thresholds = FareThresholds().fit(train)
    true_category, fallback = thresholds.transform(test)
    test_metrics = {}
    predictions = {}
    for task, result in selected.items():
        prediction = result["model"].predict(test[FEATURES])
        predictions[task] = prediction
        truth = true_category if task == "category" else test[task]
        test_metrics[task] = metrics(truth, prediction, task)
        print("Test", task, result["algorithm"], test_metrics[task], flush=True)
    confirmation_labels, confirmation_fallback = thresholds.transform(confirmation)
    confirmation_predictions = {task: result["model"].predict(confirmation[FEATURES])
                                for task, result in selected.items()}
    confirmation_metrics = {task: metrics(confirmation_labels if task == "category" else confirmation[task],
                                         confirmation_predictions[task], task)
                            for task in selected}
    print("Xác nhận bổ sung:", confirmation_metrics, flush=True)
    indirect, _ = thresholds.transform(test, predictions["price"])
    direct_scores = metrics(true_category, predictions["category"], "category")
    indirect_scores = metrics(true_category, indirect, "category")
    comparisons = []
    searches, cvs = [], []
    for result in candidates:
        row = {"task": result["task"], "algorithm": result["algorithm"], "config": result["config"],
               "selected": result is selected[result["task"]], "fit_seconds": result["fit_seconds"],
               "predict_seconds": result["predict_seconds"], "train_sample_size": min(2000, len(train))}
        for prefix, values in [("train_sample", result["train_metrics"]), ("validation", result["validation_metrics"]),
                               ("default_validation", result["default_metrics"])]:
            row.update({prefix + "_" + k: v for k, v in values.items()})
        if row["selected"]:
            row.update({"test_" + k: v for k, v in test_metrics[result["task"]].items()})
            row.update({"confirmation_" + k: v for k, v in confirmation_metrics[result["task"]].items()})
        comparisons.append(row)
        for record in result["search"]:
            item = dict(record)
            scores = item.pop("scores")
            item.update({f"fold_{i+1}": value for i, value in enumerate(scores)})
            searches.append(item)
        scores = result["cv_scores"]
        cvs.append({"task": result["task"], "algorithm": result["algorithm"], "configuration": result["config"],
                    "method": "StratifiedKFold", "n_folds": len(scores), "sample_size": len(group_sample),
                    "fallback_rate_by_fold": json.dumps(normal_fallback),
                    **{f"fold_{i+1}": value for i, value in enumerate(scores)},
                    "mean": np.mean(scores), "std": np.std(scores)})
    for task, scores in group_results.items():
        cvs.append({"task": task, "algorithm": selected[task]["algorithm"],
                    "configuration": selected[task]["config"], "method": "GroupKFold flight",
                    "n_folds": len(scores), "sample_size": len(group_sample),
                    "fallback_rate_by_fold": json.dumps(group_fallback),
                    **{f"fold_{i+1}": value for i, value in enumerate(scores)},
                    "mean": np.mean(scores), "std": np.std(scores)})
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(comparisons).to_csv(RESULTS / "model_comparison.csv", index=False)
    pd.DataFrame(searches).to_csv(RESULTS / "tuning_results.csv", index=False)
    pd.DataFrame(cvs).to_csv(RESULTS / "cv_results.csv", index=False)
    output = test[["row_id"] + FEATURES].copy()
    output["price_actual"], output["price_predicted"] = test.price, predictions["price"]
    output["price_error"] = predictions["price"] - test.price
    output["duration_actual"], output["duration_predicted"] = test.duration, predictions["duration"]
    output["duration_error_minutes"] = (predictions["duration"] - test.duration) * 60
    output["category_actual"], output["category_predicted"], output["category_indirect"] = true_category, predictions["category"], indirect
    output["partition"] = "historical_test"
    group_errors = output.groupby(["airline", "class", "stops"], observed=True).agg(
        count=("row_id", "size"), price_mae=("price_error", lambda x: np.abs(x).mean()),
        duration_mae_minutes=("duration_error_minutes", lambda x: np.abs(x).mean())).reset_index()
    group_errors.to_csv(RESULTS / "group_errors.csv", index=False)
    extra = confirmation[["row_id"] + FEATURES].copy()
    extra["price_actual"], extra["price_predicted"] = confirmation.price, confirmation_predictions["price"]
    extra["price_error"] = extra.price_predicted - extra.price_actual
    extra["duration_actual"], extra["duration_predicted"] = confirmation.duration, confirmation_predictions["duration"]
    extra["duration_error_minutes"] = (extra.duration_predicted - extra.duration_actual) * 60
    extra["category_actual"], extra["category_predicted"] = confirmation_labels, confirmation_predictions["category"]
    extra["category_indirect"] = thresholds.transform(confirmation, confirmation_predictions["price"])[0]
    extra["partition"] = "confirmation"
    pd.concat([output, extra], ignore_index=True).to_csv(RESULTS / "test_predictions.csv", index=False)
    pd.DataFrame(classification_report(true_category, predictions["category"], output_dict=True,
                                       zero_division=0)).transpose().to_csv(RESULTS / "classification_report.csv")
    baseline = {"price": metrics(test.price, np.repeat(train.price.mean(), len(test)), "price"),
                "duration": metrics(test.duration, np.repeat(train.duration.mean(), len(test)), "duration"),
                "category": metrics(true_category, np.repeat(pd.Series(thresholds.transform(train)[0]).mode()[0], len(test)), "category")}
    support = train.groupby(["airline", "source_city", "destination_city", "class"], observed=True).size()
    detailed_support = train.groupby(["airline", "source_city", "destination_city", "class",
                                      "stops", "departure_time"], observed=True).size()
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    for task, result in selected.items():
        joblib.dump(result["model"], model_dir / f"{task}_model.joblib")
    metadata = {"features": FEATURES, "seed": SEED, "dataset": str(DATA.relative_to(ROOT)),
                "sample_sizes": {k: len(v) for k, v in data.items()}, "cv_sample_size": len(group_sample),
                "classes": {f: sorted(train[f].unique().tolist()) for f in FEATURES[:-1]},
                "days_left": [int(train.days_left.min()), int(train.days_left.max())],
                "thresholds": thresholds.to_dict(),
                "fallback_counts": {k: pd.Series(thresholds.transform(v)[1]).value_counts().to_dict()
                                    for k, v in data.items()},
                "support": [{"airline": key[0], "source_city": key[1], "destination_city": key[2],
                             "class": key[3], "count": int(n)} for key, n in support.items()],
                "support_detail": [{"airline": key[0], "source_city": key[1], "destination_city": key[2],
                                    "class": key[3], "stops": key[4], "departure_time": key[5], "count": int(n)}
                                   for key, n in detailed_support.items()],
                "models": {task: {"algorithm": r["algorithm"], "config": r["config"],
                                  "parameters": r["model"].named_steps["model"].get_params(),
                                  "validation": r["validation_metrics"], "test": test_metrics[task],
                                  "confirmation": confirmation_metrics[task]}
                           for task, r in selected.items()},
                "baseline_test": baseline, "direct_test": direct_scores, "indirect_test": indirect_scores,
                "disagreement_rate": float(np.mean(indirect != predictions["category"])),
                "python_version": platform.python_version(), "sklearn_version": sklearn.__version__,
                "library_versions": {"numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
                "label_mapping": {"Cheap": "Rẻ", "Medium": "Trung bình", "Expensive": "Đắt"},
                "data_hash": json.loads((RESULTS / "split_config.json").read_text())["sha256"]}
    (model_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(test.price, predictions["price"], s=3, alpha=.25)
    axes[0].set(title="Giá thực tế và dự đoán", xlabel="Thực tế (INR)", ylabel="Dự đoán (INR)")
    axes[1].scatter(test.duration, predictions["duration"], s=3, alpha=.25)
    axes[1].set(title="Thời lượng thực tế và dự đoán", xlabel="Thực tế (giờ)", ylabel="Dự đoán (giờ)")
    labels = ["Cheap", "Medium", "Expensive"]
    matrix = confusion_matrix(true_category, predictions["category"], labels=labels)
    axes[2].imshow(matrix, cmap="Blues")
    axes[2].set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels,
                xlabel="Dự đoán", ylabel="Thực tế", title="Ma trận nhầm lẫn")
    for i in range(3):
        for j in range(3):
            axes[2].text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / "evaluation.png", dpi=200); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(predictions["price"], predictions["price"] - test.price, s=3, alpha=.2)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set(title="Sai số giá", xlabel="Giá dự đoán (INR)", ylabel="Dự đoán − thực tế (INR)")
    axes[1].scatter(predictions["duration"], predictions["duration"] - test.duration, s=3, alpha=.2)
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set(title="Sai số thời lượng", xlabel="Dự đoán (giờ)", ylabel="Dự đoán − thực tế (giờ)")
    values = [direct_scores["f1_macro"], indirect_scores["f1_macro"]]
    axes[2].bar(["Trực tiếp", "Gián tiếp"], values, color=["#24548a", "#73a3cf"])
    axes[2].set(title="So sánh phân loại", ylabel="Macro F1", ylim=(0, 1))
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / "errors.png", dpi=200); plt.close(fig)
    # Biểu đồ sử dụng chính cây giá đã nghiên cứu, không huấn luyện mô hình bổ sung.
    from sklearn.tree import plot_tree
    tree = next(x["model"] for x in candidates if x["task"] == "price" and x["algorithm"] == "Decision Tree")
    names = tree.named_steps["preprocess"].get_feature_names_out()
    importance = tree.named_steps["model"].feature_importances_
    order = np.argsort(importance)[-10:]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    axes[0].barh([str(names[i]).replace("categorical__", "").replace("numeric__", "") for i in order], importance[order])
    axes[0].set(title="Độ quan trọng đặc trưng: cây giá", xlabel="Tỷ trọng")
    plot_tree(tree.named_steps["model"], feature_names=names, max_depth=2, filled=True, fontsize=6, ax=axes[1])
    axes[1].set_title("Ba tầng đầu của cây giá")
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / "tree.png", dpi=200); plt.close(fig)
    make_report_artifacts()
    print("Đã lưu mô hình và kết quả.", flush=True)


if __name__ == "__main__":
    main()
