import pandas as pd
import logging
import re
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)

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



import pandas as pd
import logging

logger = logging.getLogger(__name__)

import pandas as pd

def drop_redundant_features(df: pd.DataFrame,
                            redundant_features_map: dict,
                            df_name: str = "DataFrame") -> pd.DataFrame:
    """
    Drops redundant features from the DataFrame based on a mapping.

    Args:
        df (pd.DataFrame): Input DataFrame.
        redundant_features_map (dict): Dictionary with primary keys mapping to list of redundant columns.
        df_name (str): A name to identify the DataFrame (e.g., 'train', 'test') for logging.

    Returns:
        pd.DataFrame: Cleaned DataFrame with redundant columns removed.
    """

    all_redundant_cols = [col for group in redundant_features_map.values() for col in group]
    unique_redundant_cols = list(set(all_redundant_cols))

    existing_columns = [col for col in unique_redundant_cols if col in df.columns]
    missing_columns = [col for col in unique_redundant_cols if col not in df.columns]

    if not existing_columns:
        print(f"[{df_name}] No redundant columns were found in the DataFrame.")
        return df.copy()

    df_cleaned = df.drop(columns=existing_columns)

    print(f"[{df_name}] A total of {len(existing_columns)} redundant columns were removed.")
    print(f"[{df_name}] The DataFrame now contains {len(df_cleaned.columns)} columns.")

    if missing_columns:
        print(f"[{df_name}] Note: The following expected redundant columns were not found in the DataFrame: {missing_columns}")

    return df_cleaned


