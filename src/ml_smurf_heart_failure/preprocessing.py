from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

import pandas as pd

def drop_images(dataset):
    del dataset["img_filename"]

def drop_professions(dataset):
    del dataset["profession"]

feature_types = {
    "age": "numeric",
    "blood_pressure": "numeric",
    "calcium": "numeric",
    "cholesterol": "numeric",
    "hemoglobin": "numeric",
    "height": "numeric",
    "potassium": "numeric",
    "profession": "categorical",
    "sarsaparilla": "ordinal",
    "smurfberry_liquor": "ordinal",
    "smurfin_donuts": "ordinal",
    "vitamin_D": "numeric",
    "weight": "numeric"
}

features = feature_types.keys()

def make_preprocessor(selected_features=features, scaling=False):
    numeric = [f for f in selected_features if feature_types[f] == "numeric"]
    categorical = [f for f in selected_features if feature_types[f] == "categorical"]
    ordinal = [f for f in selected_features if feature_types[f] == "ordinal"]

    if scaling:
        return ColumnTransformer([
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("ordinal", Pipeline([("encoder", OrdinalEncoder(categories=[["very_low", "low", "moderate", "high", "very_high"]] * len(ordinal))), ("scaler", StandardScaler())]), ordinal),
        ])
    else:
        return ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("ordinal", OrdinalEncoder(categories=[["very_low", "low", "moderate", "high", "very_high"]] * len(ordinal)), ordinal),
        ], remainder="passthrough")

def ordinal_encode(train_ds, test_dss):
    ordinal = [f for f in features if feature_types[f] == "ordinal"]
    
    enc = OrdinalEncoder(categories=[["very_low", "low", "moderate", "high", "very_high"]] * len(ordinal))
    
    train_ds[ordinal] = enc.fit_transform(train_ds[ordinal])

    for ds in test_dss:
        ds[ordinal] = enc.transform(ds[ordinal])

def onehot_encode(train_ds, test_dss):
    categorical = [f for f in features if feature_types[f] == "categorical"]

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    train_ds[enc.get_feature_names_out(categorical)] = enc.fit_transform(train_ds[categorical])
    train_ds.drop(columns=categorical, inplace=True)

    for ds in test_dss:
        ds[enc.get_feature_names_out(categorical)] = enc.transform(ds[categorical])
        ds.drop(columns=categorical, inplace=True)