from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_model(name: str, scale_pos_weight: float | None = None):
    """
    Return a configured model based on its name.
    """

    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )

    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

    if name == "xgboost":
        params = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
        }

        if scale_pos_weight is not None:
            params["scale_pos_weight"] = scale_pos_weight

        return XGBClassifier(**params)

    raise ValueError(f"Unknown model: {name}")