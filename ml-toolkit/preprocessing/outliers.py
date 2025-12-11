import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from scipy import stats

def remove_outliers_iqr(X, factor=1.5):
    """Remove outliers using IQR method."""
    Q1 = X.quantile(0.25)
    Q3 = X.quantile(0.75)
    IQR = Q3 - Q1
    mask = ~((X < (Q1 - factor * IQR)) | (X > (Q3 + factor * IQR))).any(axis=1)
    return X[mask].reset_index(drop=True)

def remove_outliers_zscore(X, threshold=3):
    """Remove outliers based on Z-score."""
    z = np.abs(stats.zscore(X))
    mask = (z < threshold).all(axis=1)
    return X[mask].reset_index(drop=True)

def remove_outliers_isoforest(X, contamination=0.05, random_state=42):
    """Remove outliers using Isolation Forest."""
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    yhat = iso.fit_predict(X)
    mask = yhat != -1
    return X[mask].reset_index(drop=True)
