import pandas as pd

def remove_duplicates(X, subset=None, keep="first"):
    """
    Remove duplicate rows from a DataFrame.
    
    Parameters:
    - X: pandas DataFrame
    - subset: list of column names to check for duplicates (default = all)
    - keep: {'first', 'last', False} which duplicate to keep
    
    Returns:
    - Cleaned DataFrame and number of duplicates removed
    """
    before = len(X)
    X_cleaned = X.drop_duplicates(subset=subset, keep=keep)
    removed = before - len(X_cleaned)
    return X_cleaned.reset_index(drop=True), removed
