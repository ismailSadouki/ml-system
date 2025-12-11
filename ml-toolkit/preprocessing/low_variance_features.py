from sklearn.feature_selection import VarianceThreshold
import pandas as pd

def remove_low_variance_features(X, threshold=0.0):
    """
    Remove features with variance below the given threshold.
    Returns filtered DataFrame and list of removed columns.
    """
    selector = VarianceThreshold(threshold=threshold)
    X_reduced = selector.fit_transform(X)
    kept_cols = X.columns[selector.get_support()]
    removed = list(set(X.columns) - set(kept_cols))
    return pd.DataFrame(X_reduced, columns=kept_cols), removed
