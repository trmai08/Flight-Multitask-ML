"""Cây quyết định Scikit-learn cho ba nhiệm vụ.

Cây chọn điều kiện chia để giảm MSE trong hồi quy hoặc Gini/entropy trong
phân loại; dự đoán theo giá trị ở lá. max_depth giới hạn độ sâu,
min_samples_split giới hạn số mẫu tối thiểu để tách và min_samples_leaf
giới hạn số mẫu ở mỗi lá, góp phần kiểm soát overfitting.
"""
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from preprocessing import SEED, make_preprocessor, evaluate_candidates, prepare_data, configure_console


def fit_model(pipeline, X, y):
    """Huấn luyện Pipeline Decision Tree trên phần dữ liệu được cung cấp."""
    return pipeline.fit(X, y)


def train_decision_tree(data):
    """So sánh độ sâu và số mẫu tối thiểu ở lá trên các fold Train."""
    results = []
    for task in ("price", "duration", "category"):
        estimator = DecisionTreeClassifier if task == "category" else DecisionTreeRegressor
        configs = [("default", {}), ("depth8_leaf5", {"max_depth": 8, "min_samples_leaf": 5}),
                   ("depth12_leaf5", {"max_depth": 12, "min_samples_leaf": 5}),
                   ("depth16_leaf10", {"max_depth": 16, "min_samples_leaf": 10}),
                   ("depth5_leaf5", {"max_depth": 5, "min_samples_leaf": 5}),
                   ("depth16_leaf5", {"max_depth": 16, "min_samples_leaf": 5}),
                   ("depth12_leaf10", {"max_depth": 12, "min_samples_leaf": 10}),
                   ("depth12_split20_leaf5", {"max_depth": 12, "min_samples_split": 20, "min_samples_leaf": 5})]
        if task == "category":
            configs += [("depth12_entropy", {"max_depth": 12, "min_samples_leaf": 5, "criterion": "entropy"}),
                        ("depth12_balanced", {"max_depth": 12, "min_samples_leaf": 5, "class_weight": "balanced"})]
        candidates = [(name, Pipeline([("preprocess", make_preprocessor(False)),
                                        ("model", estimator(random_state=SEED, **params))]))
                      for name, params in configs]
        results.append(evaluate_candidates(data, "Decision Tree", candidates, task, fit_model))
    return results


def main():
    configure_console()
    for result in train_decision_tree(prepare_data()):
        print(result["task"], result["validation_metrics"])


if __name__ == "__main__":
    main()
