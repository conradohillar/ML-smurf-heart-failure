from sklearn.metrics import make_scorer
import numpy as np

def rw_rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    w = 1 + y_true / 0.1
    return np.sqrt(np.sum(w * (y_true - y_pred)**2) / np.sum(w))

def make_rw_rmse_scorer():
    return make_scorer(rw_rmse, greater_is_better=False)