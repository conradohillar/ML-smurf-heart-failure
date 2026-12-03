from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import comb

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
    n_jobs=-1,
    iterate_features=False
):
    features = list(feature_types.keys())

    missing = set(features) - set(X_train.columns)
    if missing:
        raise ValueError(f"Features not found in X_train: {missing}")

    y = np.asarray(y_train).ravel()
    results = []
    
    for n_features in range(1 if iterate_features else min(max_features, len(features)), min(max_features, len(features)) + 1):
        subsets = combinations(features, n_features)
        total_subsets = comb(len(features), n_features)
        
        print("Trying ",n_features, "feature combinations,", total_subsets, "runs in total", flush=True)
        
        for i, subset in enumerate(subsets, start=1):
            progress = int(i / total_subsets * 100)
            if progress % 10 == 0 and int((i - 1) / total_subsets * 100) < progress:
                print(f"{progress}% completed ({i}/{total_subsets})", flush=True)
                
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

    best_subsets = (
        results_df
        .loc[results_df.groupby("model")["rw_rmse_mean"].idxmin()]
        .sort_values("rw_rmse_mean")
        .reset_index(drop=True)
    )

    print("\nBest feature subset per model:\n")

    for _, row in best_subsets.iterrows():
        print(f"{row['model']}:")
        print(f"  RW-RMSE: {row['rw_rmse_mean']:.5f} ± {row['rw_rmse_std']:.5f}")
        print(f"  Features ({row['n_features']}): {row['features']}")
        print()

    return results_df, best_subsets