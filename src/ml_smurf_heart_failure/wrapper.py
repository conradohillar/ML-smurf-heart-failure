from sklearn.model_selection import cross_val_score

def backward_search(features_list, model, n_features, eval_criterion, X_train, X_val, y_train, y_val):
    remaining_features = features_list.copy()
    feature_amount_error = {}
    selected_features = remaining_features.copy() if n_features == len(remaining_features) else None

    while len(remaining_features) > 1:
        model.fit(X_train[remaining_features].values, y_train.values.ravel())
        y_pred = model.predict(X_val[remaining_features].values)
        feature_amount_error[len(remaining_features)] = eval_criterion(
            y_val.values.ravel(), y_pred
        )

        feature_rmse_map = {}

        for feature in remaining_features:
            candidate_features = remaining_features.copy()
            candidate_features.remove(feature)

            model.fit(X_train[candidate_features].values, y_train.values.ravel())
            y_pred = model.predict(X_val[candidate_features].values)

            feature_rmse_map[feature] = eval_criterion(
                y_val.values.ravel(), y_pred
            )

        feature_to_remove = min(feature_rmse_map, key=feature_rmse_map.get)
        remaining_features.remove(feature_to_remove)

        if len(remaining_features) == n_features:
            selected_features = remaining_features.copy()

    model.fit(X_train[remaining_features].values, y_train.values.ravel())
    y_pred = model.predict(X_val[remaining_features].values)
    feature_amount_error[1] = eval_criterion(y_val.values.ravel(), y_pred)

    return {
        "selected_features": selected_features,
        "feature_amount_error": feature_amount_error
    }

def forward_search(features_list, model_factory, n_features, X_train, y_train, cv, scoring, print_results=True):
    selected_features = []
    remaining_features = features_list.copy()
    feature_amount_error = {}

    for i in range(1, min(n_features, len(features_list))+1):
        feature_rmse_map = {}

        for feature in remaining_features:
            features = selected_features + [feature]
            model = model_factory(features)

            scores = cross_val_score(model, X_train[features], y_train.values.ravel(), cv=cv, scoring=scoring, n_jobs=-1)
            error = -scores.mean()
            feature_rmse_map[feature] = error

        best_feature = min(feature_rmse_map, key=feature_rmse_map.get)
        best_error = feature_rmse_map[best_feature]

        selected_features.append(best_feature)
        remaining_features.remove(best_feature)

        feature_amount_error[i] = best_error
    if print_results: print(selected_features, "error:", round(feature_amount_error[min(n_features, len(features_list))],5))

    return {
        "selected_features": selected_features[:min(n_features, len(features_list))],
        "feature_amount_error": feature_amount_error
    }