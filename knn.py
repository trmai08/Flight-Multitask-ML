"""KNN Scikit-learn cho hai bài toán hồi quy và một bài toán phân loại."""
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.pipeline import Pipeline
from preprocessing import make_preprocessor, evaluate_candidates, prepare_data, configure_console


def fit_model(pipeline, X, y):
    """Huấn luyện Pipeline KNN trên phần dữ liệu được cung cấp."""
    return pipeline.fit(X, y)


def train_knn(data):
    """Thử nghiệm các giá trị K trên cùng các fold Train."""
    results = []
    for task in ("price", "duration", "category"):
        estimator = KNeighborsClassifier if task == "category" else KNeighborsRegressor
        configs = [("default", {}), ("k3_uniform", {"n_neighbors": 3}),
                   ("k7_uniform", {"n_neighbors": 7}), ("k11_uniform", {"n_neighbors": 11}),
                   ("k21_uniform", {"n_neighbors": 21}), ("k31_uniform", {"n_neighbors": 31})]
        candidates = [(name, Pipeline([("preprocess", make_preprocessor(True)),
                                        ("model", estimator(**params))]))
                      for name, params in configs]
        results.append(evaluate_candidates(data, "KNN", candidates, task, fit_model))
    return results


def main():
    configure_console()
    for result in train_knn(prepare_data()):
        print(result["task"], result["validation_metrics"])


if __name__ == "__main__":
    main()
