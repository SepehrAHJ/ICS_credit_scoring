import pandas as pd
import re


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes column names by converting them to lowercase,
    replacing spaces and special characters with underscores.

    Args:
        df (pd.DataFrame): Input dataframe.

    Returns:
        pd.DataFrame: Dataframe with standardized column names.
    """
    df_copy = df.copy()
    new_columns = []
    for col in df_copy.columns:
        # 1. Convert to lowercase
        new_col = col.lower()
        # 2. Replace spaces and common special characters with underscores
        new_col = re.sub(r'[^a-z0-9_]+', '_', new_col) # Replace non-alphanumeric (except _) with _
        new_col = new_col.strip('_') # Remove leading/trailing underscores
        # 3. Handle multiple underscores (e.g., __) by replacing them with a single underscore
        new_col = re.sub(r'_+', '_', new_col)
        new_columns.append(new_col)
    df_copy.columns = new_columns
    return df_copy

def get_constant_and_high_nan_columns(df, nan_threshold=0.9):
    """
    Remove columns that are constant or have too many missing values.

    Parameters:
        df (pd.DataFrame): Input dataframe.
        nan_threshold (float): Threshold for fraction of missing values to drop column.

    Returns:
        pd.DataFrame: DataFrame after dropping useless columns.
    """
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    high_nan_cols = [col for col in df.columns if df[col].isna().mean() >= nan_threshold]

    cols_to_drop = list(set(constant_cols + high_nan_cols))

    return cols_to_drop
