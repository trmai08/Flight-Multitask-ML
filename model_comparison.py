"""Điều phối thí nghiệm, chọn bằng Validation và đánh giá Test một lần."""
import json
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupKFold
from preprocessing import (ROOT, DATA, RESULTS, FEATURES, SEED, FareThresholds,
                           prepare_data, metrics, cv_folds, cross_validate_pipeline,
                           main as preprocessing_main)
from linear_regression import train_linear_regression
from knn import train_knn
from decision_tree import train_decision_tree


def main():
    preprocessing_main()
    data = prepare_data()
    train, validation, test, confirmation = (data[k] for k in ("train", "validation", "test", "confirmation"))
    print("Bắt đầu tám ứng viên; CV dùng mẫu con Train 10.000 dòng.", flush=True)
    candidates = (train_linear_regression(data) + train_knn(data) + train_decision_tree(data))
    selected = {}
    for task in ("price", "duration", "category"):
        options = [x for x in candidates if x["task"] == task]
        selected[task] = max(options, key=lambda x: x["validation_metrics"]["f1_macro"]) if task == "category" else min(options, key=lambda x: x["validation_metrics"]["rmse"])
    group_sample, normal_folds = cv_folds(train)
    group_folds = list(GroupKFold(n_splits=5).split(group_sample, groups=group_sample.flight))
    for fit_idx, val_idx in group_folds:
        assert set(group_sample.iloc[fit_idx].flight).isdisjoint(group_sample.iloc[val_idx].flight)
    group_results = {}
    for task, result in selected.items():
        scores = cross_validate_pipeline(result["model"], task, group_sample, group_folds)
        group_results[task] = scores
        print("GroupKFold", task, scores, flush=True)
    thresholds = FareThresholds().fit(train)
    true_category, _ = thresholds.transform(test)
    test_metrics = {}
    predictions = {}
    for task, result in selected.items():
        prediction = result["model"].predict(test[FEATURES])
        predictions[task] = prediction
        truth = true_category if task == "category" else test[task]
        test_metrics[task] = metrics(truth, prediction, task)
        print("Test", task, result["algorithm"], test_metrics[task], flush=True)
    confirmation_labels, _ = thresholds.transform(confirmation)
    confirmation_predictions = {task: result["model"].predict(confirmation[FEATURES])
                                for task, result in selected.items()}
    confirmation_metrics = {task: metrics(confirmation_labels if task == "category" else confirmation[task],
                                         confirmation_predictions[task], task)
                            for task in selected}
    print("Xác nhận bổ sung:", confirmation_metrics, flush=True)
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    for task, result in selected.items():
        joblib.dump(result["model"], model_dir / f"{task}_model.joblib")
    pd.DataFrame(classification_report(true_category, predictions["category"], output_dict=True,
                                       zero_division=0)).transpose().to_csv(RESULTS / "classification_report.csv")
    print("Đã lưu mô hình và kết quả cơ bản.", flush=True)


if __name__ == "__main__":
    main()
