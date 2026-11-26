from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import cross_validate
from sklearn.feature_selection import SequentialFeatureSelector


def compare_feature_subsets(
    X_train,
    y_train,
    feature_types,
    model_factories,
    cv,
    scoring,
    max_features=6,
    n_jobs=-1
):
    features = list(feature_types.keys())

    missing = set(features) - set(X_train.columns)
    if missing:
        raise ValueError(f"Features not found in X_train: {missing}")

    y = np.asarray(y_train).ravel()
    results = []

    for n_features in range(1, min(max_features, len(features)) + 1):
        print("Trying ", n_features, " feature combinations", flush=True)
        subsets = combinations(features, n_features)

        for subset in subsets:
            subset = list(subset)
            X_subset = X_train[subset]

            for model_name, model_factory in model_factories.items():
                model = model_factory(subset)
                scores = cross_validate(
                    model,
                    X_subset,
                    y,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=n_jobs,
                    error_score="raise"
                )

                fold_scores = -scores["test_score"]

                results.append({
                    "model": model_name,
                    "n_features": n_features,
                    "features": subset,
                    "rw_rmse_mean": fold_scores.mean(),
                    "rw_rmse_std": fold_scores.std()
                })

    results_df = pd.DataFrame(results)

    # Average RW-RMSE across all subsets of each size
    average_scores = (
        results_df
        .groupby(["model", "n_features"])["rw_rmse_mean"]
        .mean()
        .reset_index()
    )

    # Best subset for each model
    best_subsets = (
        results_df
        .loc[results_df.groupby("model")["rw_rmse_mean"].idxmin()]
        .sort_values("rw_rmse_mean")
        .reset_index(drop=True)
    )

    # Plot average RW-RMSE by number of features
    plt.figure(figsize=(10, 6))

    for model_name, group in average_scores.groupby("model"):
        plt.plot(
            group["n_features"],
            group["rw_rmse_mean"],
            marker="o",
            label=model_name
        )

    plt.xlabel("Number of features")
    plt.ylabel("Average RW-RMSE")
    plt.title("Average RW-RMSE by number of features")
    plt.xticks(range(1, max_features + 1))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Print best subset for each model
    print("\nBest feature subset per model:\n")

    for _, row in best_subsets.iterrows():
        print(f"{row['model']}:")
        print(f"  RW-RMSE: {row['rw_rmse_mean']:.5f} ± {row['rw_rmse_std']:.5f}")
        print(f"  Features ({row['n_features']}): {row['features']}")
        print()

    return results_df, best_subsets

from sklearn.feature_selection import SequentialFeatureSelector