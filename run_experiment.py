import os

import pandas as pd
import yaml

from src.data.loader import load_credit_card_data
from src.experiments.manager import ExperimentManager


def main():

    # --------------------------------------------------
    # Load configuration
    # --------------------------------------------------

    with open("configs/experiment.yaml", "r") as file:
        config = yaml.safe_load(file)

    experiment_config = config["experiment"]
    dataset_config = config["dataset"]
    validation_config = config["validation"]

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    print("\nLoading dataset...")

    X_train, X_test, y_train, y_test = load_credit_card_data(
        path=dataset_config["path"],
        test_size=dataset_config["test_size"],
        random_state=experiment_config["random_state"],
    )

    print(f"Training samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")

    print(
        f"Training fraud cases: "
        f"{y_train.sum():,}"
    )

    print(
        f"Test fraud cases: "
        f"{y_test.sum():,}"
    )

    # --------------------------------------------------
    # Create experiment manager
    # --------------------------------------------------

    manager = ExperimentManager(
        models=config["models"],
        folds=validation_config["folds"],
        random_state=experiment_config["random_state"],
    )

    # --------------------------------------------------
    # Run experiments
    # --------------------------------------------------

    results = manager.run(
        X_train,
        y_train,
    )

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    os.makedirs("results", exist_ok=True)

    output_path = (
        f"results/{experiment_config['name']}.csv"
    )

    results.to_csv(
        output_path,
        index=False,
    )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n")
    print("=" * 80)
    print("EXPERIMENT RESULTS")
    print("=" * 80)

    print(
        results[
            [
                "model",
                "accuracy_mean",
                "precision_mean",
                "recall_mean",
                "f1_mean",
                "roc_auc_mean",
                "pr_auc_mean",
            ]
        ].to_string(index=False)
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()