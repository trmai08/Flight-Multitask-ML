"""Hồi quy tuyến tính Scikit-learn cho giá và thời lượng."""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from preprocessing import FEATURES, make_preprocessor, metrics, prepare_data


def fit_model(pipeline, X, y):
    """Huấn luyện Pipeline Linear Regression trên phần dữ liệu được cung cấp."""
    return pipeline.fit(X, y)


def train_linear_regression(data):
    """Fit hai Pipeline độc lập cho giá vé và thời lượng hành trình."""
    train, validation = data["train"], data["validation"]
    results = []
    for task in ("price", "duration"):
        model = Pipeline([("preprocess", make_preprocessor()), ("model", LinearRegression())])
        fit_model(model, train[FEATURES], train[task])
        pred = model.predict(validation[FEATURES])
        results.append({"task": task, "model": model, "validation_metrics": metrics(validation[task], pred, task)})
    return results


def main():
    for result in train_linear_regression(prepare_data()):
        print(result["task"], result["validation_metrics"])


if __name__ == "__main__":
    main()
