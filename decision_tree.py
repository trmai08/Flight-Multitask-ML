"""Cây quyết định Scikit-learn cho ba nhiệm vụ."""
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from preprocessing import SEED, make_preprocessor, evaluate_candidates, prepare_data, configure_console


def fit_model(pipeline, X, y):
    """Huấn luyện Pipeline Decision Tree trên phần dữ liệu được cung cấp."""
    return pipeline.fit(X, y)


def train_decision_tree(data):
    """Huấn luyện cây quyết định mặc định cho cả ba nhiệm vụ."""
    results = []
    for task in ("price", "duration", "category"):
        estimator = DecisionTreeClassifier if task == "category" else DecisionTreeRegressor
        candidates = [("default", Pipeline([("preprocess", make_preprocessor(True)),
                                            ("model", estimator(random_state=SEED))]))]
        results.append(evaluate_candidates(data, "Decision Tree", candidates, task, fit_model))
    return results


def main():
    configure_console()
    for result in train_decision_tree(prepare_data()):
        print(result["task"], result["validation_metrics"])


if __name__ == "__main__":
    main()
