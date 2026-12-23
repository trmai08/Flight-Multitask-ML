"""Hồi quy tuyến tính Scikit-learn cho dự đoán giá vé."""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from preprocessing import FEATURES, make_preprocessor, metrics, prepare_data


def train_linear_regression(data):
    """Huấn luyện Pipeline Linear Regression cơ bản cho giá vé."""
    train, validation = data["train"], data["validation"]
    model = Pipeline([("preprocess", make_preprocessor()), ("model", LinearRegression())])
    model.fit(train[FEATURES], train["price"])
    pred = model.predict(validation[FEATURES])
    return [{"task": "price", "model": model, "validation_metrics": metrics(validation["price"], pred, "price")}]


def main():
    for result in train_linear_regression(prepare_data()):
        print(result["task"], result["validation_metrics"])


if __name__ == "__main__":
    main()
