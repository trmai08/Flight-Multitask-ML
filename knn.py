"""KNN Scikit-learn cho hai bài toán hồi quy và một bài toán phân loại.

Khoảng cách Manhattan là tổng trị tuyệt đối độ lệch; Euclidean là căn tổng
bình phương độ lệch. Hồi quy lấy trung bình các láng giềng, phân loại
bỏ phiếu; trọng số distance ưu tiên láng giềng gần. Hòa khoảng cách ở ranh
giới K có thể khiến kết quả phụ thuộc thứ tự mẫu hoặc phiên bản thư viện.
"""
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.pipeline import Pipeline
from preprocessing import make_preprocessor, evaluate_candidates, prepare_data, configure_console


def fit_model(pipeline, X, y):
    """Huấn luyện Pipeline KNN trên phần dữ liệu được cung cấp."""
    return pipeline.fit(X, y)


def train_knn(data):
    """Thử K, khoảng cách và trọng số trên cùng các fold Train."""
    results = []
    for task in ("price", "duration", "category"):
        estimator = KNeighborsClassifier if task == "category" else KNeighborsRegressor
        configs = [("default", {}, True), ("k3_uniform", {"n_neighbors": 3}, True),
                   ("k7_uniform", {"n_neighbors": 7}, True), ("k11_uniform", {"n_neighbors": 11}, True),
                   ("k21_uniform", {"n_neighbors": 21}, True), ("k31_uniform", {"n_neighbors": 31}, True),
                   ("k11_distance", {"n_neighbors": 11, "weights": "distance"}, True),
                   ("k11_manhattan", {"n_neighbors": 11, "p": 1}, True),
                   ("k11_unscaled", {"n_neighbors": 11}, False)]
        candidates = [(name, Pipeline([("preprocess", make_preprocessor(scale)),
                                        ("model", estimator(**params, n_jobs=1))]))
                      for name, params, scale in configs]
        results.append(evaluate_candidates(data, "KNN", candidates, task, fit_model))
    return results


def main():
    configure_console()
    for result in train_knn(prepare_data()):
        print(result["task"], result["validation_metrics"])


if __name__ == "__main__":
    main()
