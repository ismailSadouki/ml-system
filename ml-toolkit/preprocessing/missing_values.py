import pandas as pd
from sklearn.impute import SimpleImputer

def statistical_imputation(df: pd.DataFrame, strategy: str = "mean", columns=None):
    """
    Perform statistical imputation on given columns.
    
    Parameters:
        df (pd.DataFrame): The input DataFrame
        strategy (str): 'mean', 'median', or 'most_frequent'
        columns (list): List of columns to impute; if None, all numeric columns are used.
    
    Returns:
        pd.DataFrame: DataFrame with imputed values
    """
    if columns is None:
        columns = df.select_dtypes(include=["number"]).columns

    imputer = SimpleImputer(strategy=strategy)
    df[columns] = imputer.fit_transform(df[columns])
    return df
