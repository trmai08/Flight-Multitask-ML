"""Hồi quy tuyến tính Scikit-learn cho giá và thời lượng.

Dự đoán y = b + Xw, trong đó b là intercept và w là các hệ số.
Ước lượng bình phương tối thiểu tìm hệ số làm nhỏ tổng bình phương sai số.
One-hot đầy đủ cùng intercept gây phụ thuộc tuyến tính giữa một số cột;
hệ số riêng có thể không duy nhất dù dự đoán vẫn xác định.
"""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from preprocessing import make_preprocessor, evaluate_candidates, prepare_data, configure_console


def fit_model(pipeline, X, y):
    """Huấn luyện Pipeline Linear Regression trên phần dữ liệu được cung cấp."""
    return pipeline.fit(X, y)


def train_linear_regression(data):
    """Fit hai Pipeline độc lập; OLS thông thường không cần tìm lưới tham số."""
    results = []
    for task in ("price", "duration"):
        model = Pipeline([("preprocess", make_preprocessor()), ("model", LinearRegression())])
        results.append(evaluate_candidates(data, "Linear Regression", [("default", model)], task, fit_model))
    return results


def main():
    configure_console()
    for result in train_linear_regression(prepare_data()):
        print(result["task"], result["validation_metrics"])


if __name__ == "__main__":
    main()
