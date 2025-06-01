import pandas as pd


def drop_constant_and_high_nan_columns(df, nan_threshold=0.9):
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

    df.drop(columns=cols_to_drop, inplace=True)