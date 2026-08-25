import time

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from src.models.registry import get_model
from src.evaluation.metrics import calculate_metrics


class ExperimentManager:

    def __init__(
        self,
        models,
        folds=5,
        random_state=42,
    ):
        self.models = models
        self.folds = folds
        self.random_state = random_state

    def run(self, X, y):

        results = []

        cv = StratifiedKFold(
            n_splits=self.folds,
            shuffle=True,
            random_state=self.random_state,
        )

        # Used for XGBoost class imbalance
        negative = (y == 0).sum()
        positive = (y == 1).sum()

        scale_pos_weight = negative / positive

        print(f"Class 0: {negative}")
        print(f"Class 1: {positive}")
        print(f"Scale pos weight: {scale_pos_weight:.2f}")

        for model_name in self.models:

            print("\n" + "=" * 60)
            print(f"Running: {model_name}")
            print("=" * 60)

            fold_results = []

            for fold, (train_idx, val_idx) in enumerate(
                cv.split(X, y),
                start=1,
            ):

                X_train = X.iloc[train_idx]
                X_val = X.iloc[val_idx]

                y_train = y.iloc[train_idx]
                y_val = y.iloc[val_idx]

                model = get_model(
                    model_name,
                    scale_pos_weight=scale_pos_weight,
                )

                start_time = time.perf_counter()

                model.fit(X_train, y_train)

                training_time = time.perf_counter() - start_time

                y_pred = model.predict(X_val)

                y_probability = model.predict_proba(X_val)[:, 1]

                metrics = calculate_metrics(
                    y_val,
                    y_pred,
                    y_probability,
                )

                metrics["model"] = model_name
                metrics["fold"] = fold
                metrics["training_time"] = training_time

                fold_results.append(metrics)

                print(
                    f"Fold {fold}: "
                    f"F1={metrics['f1']:.4f} | "
                    f"Recall={metrics['recall']:.4f} | "
                    f"PR-AUC={metrics['pr_auc']:.4f}"
                )

            # Aggregate CV results
            fold_df = pd.DataFrame(fold_results)

            summary = {
                "model": model_name,
            }

            metric_names = [
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "training_time",
            ]

            for metric in metric_names:

                summary[f"{metric}_mean"] = fold_df[metric].mean()
                summary[f"{metric}_std"] = fold_df[metric].std()

            results.append(summary)

        return pd.DataFrame(results)