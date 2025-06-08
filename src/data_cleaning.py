import pandas as pd
import logging
import re
from typing import Dict, List, Optional

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

from src.config import FEATURES_TO_KEEP_WITH_HIGH_MEANINGFUL_MISSING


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


def count_missing_all_columns(df):
    """
    Count missing values in each column of the DataFrame and print both
    the count and percentage of missing values.

    Missing values include:
    - NaN values (for all types)
    - Common suspicious 'missing' strings (after converting all values to string),
      such as 'n/a', 'na', 'none', 'null', 'unknown', empty string, or whitespace.

    Parameters:
        df (pd.DataFrame): The input DataFrame to analyze.

    Returns:
        None: Prints column name, number of missing values, and percentage missing.
    """
    suspect_values = ['n/a', 'na', 'none', 'null', 'unknown', '', ' ']
    missing_summary = {}

    total_rows = len(df)

    for col in df.columns:
        # Count true NaNs
        num_nan = df[col].isna().sum()

        # Count suspicious textual missing values
        num_suspects = df[col].astype(str).str.strip().str.lower().isin(suspect_values).sum()

        total_missing = num_nan + num_suspects
        if total_missing > 0:
            missing_pct = (total_missing / total_rows) * 100
            missing_summary[col] = (total_missing, missing_pct)

    # Sort by count descending
    sorted_summary = dict(sorted(missing_summary.items(), key=lambda x: x[1][0], reverse=True))

    # Print results
    print(f"{'Column':<40} {'Missing':>10} {'Percent':>10}")
    print("-" * 65)
    for col, (count, pct) in sorted_summary.items():
        print(f"{col:<40} {count:>10} {pct:>9.2f}%")



def handle_high_missing_values(df: pd.DataFrame,
                               features_with_missing: FEATURES_TO_KEEP_WITH_HIGH_MEANINGFUL_MISSING,
                               df_name: str = "DataFrame"
                               ) -> pd.DataFrame:
    """
    Handel features with high, meaningful missing values that should be retained:
    - Create binary flags to indicate presence of non-missing values
    - Bin and encode values into ordinal categories based on time recency
    - Remove original feature columns to avoid redundancy
    """
    df = df.copy()  # Copy to avoid modifying original dataframe


    def _categorize_and_encode(value, config):
        """Bin and encode values for features with high missing"""
        if pd.isna(value):
            return config['encoding'][config['no_record_label']]
        for i, bin_edge in enumerate(config['bins'][1:]):
            if value <= bin_edge:
                return config['encoding'][config['labels'][i]]
        return config['encoding'][config['labels'][-1]]

    binning_config = features_with_missing['binning']
    for feature in features_with_missing['features']:
        if feature not in df.columns:
            raise ValueError(f"Feature '{feature}' not found in dataframe")
        # Add binary flag
        df[f'has_{feature}'] = df[feature].notna().astype(int)
        # Bin and encode
        df[f'{feature}_binned'] = df[feature].apply(lambda x: _categorize_and_encode(x, binning_config))
        # Drop original column
        df = df.drop(feature, axis=1)

    print(f"[{df_name}] The DataFrame now contains {len(df.columns)} columns.")


    return df



def run_mice_imputation(df, df_test, target_cols, random_state=0):
    """
    Performs MICE imputation on both train and test sets using only train statistics.
    """
    df = df.copy()
    df_test = df_test.copy()

    # Standardize train
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(df[target_cols])

    # Fit MICE only on train
    imputer = IterativeImputer(random_state=random_state)
    imputer.fit(scaled_train)

    # Transform train
    imputed_train = imputer.transform(scaled_train)
    df[target_cols] = scaler.inverse_transform(imputed_train)

    # Standardize and transform test
    scaled_test = scaler.transform(df_test[target_cols])
    imputed_test = imputer.transform(scaled_test)
    df_test[target_cols] = scaler.inverse_transform(imputed_test)

    return df, df_test



def drop_rows_with_removable_patterns_by_mode(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    mode: str,
    config: dict
) -> pd.DataFrame:
    """
    Drops rows from the DataFrame that match removable multivariate missing patterns,
    based on the specified mode ("train" or "test").

    Args:
        df (pd.DataFrame): Original dataset to be filtered.
        summary_df (pd.DataFrame): Output from md_pattern_missing_only().
        mode (str): Either "train" or "test".
        config (dict): Dictionary containing REMOVABLE_MISSING_PATTERNS["train"/"test"].

    Returns:
        pd.DataFrame: Filtered DataFrame with removable patterns dropped.
    """
    patterns_to_remove = config.get(mode, [])
    total_rows_before = len(df)

    if not patterns_to_remove:
        print(f"No patterns configured to remove for mode: {mode}")
        return df

    removable_feature_sets = summary_df[
        summary_df["Missing_Features"].isin(patterns_to_remove)
    ]["Missing_Features"]

    # Get indices for all matching rows to drop
    rows_to_drop = df[
        df.apply(
            lambda row: any(
                all(pd.isna(row.get(feat.strip())) for feat in pattern.split(","))
                for pattern in removable_feature_sets
            ),
            axis=1
        )
    ].index

    df_cleaned = df.drop(index=rows_to_drop)
    total_dropped = len(rows_to_drop)

    print(f"[{mode.upper()}] Dropped {total_dropped} rows out of {total_rows_before} ({round((total_dropped / total_rows_before) * 100, 4)}%)")

    return df_cleaned


def convert_emp_length_to_numeric(emp_length_series):
    """
    Converts the 'emp_length' column from string representations to numeric values.

    Handles various formats such as:
        - '3 years' → 3
        - '10+ years' → 10
        - '1 year' → 1
        - '< 1 year' → 0

    Parameters:
    emp_length_series (pd.Series): Input series containing employment length strings

    Returns:
    pd.Series: Series with converted numeric values (dtype: float)
    """

    # Define conversion mapping
    def map_emp_length(value):
        if pd.isna(value):
            return float('nan')

        # Handle special cases
        if value == '< 1 year':
            return 0.0
        if value == '1 year':
            return 1.0
        if value == '10+ years':
            return 10.0

        # Extract numeric value from patterns like "3 years"
        if 'years' in value:
            num_str = value.split()[0]
            if num_str.isdigit():
                return float(num_str)

        return float('nan')  # Fallback for unhandled formats

    return emp_length_series.apply(map_emp_length)




def preprocess_emp_title(train_series, test_series, n_clusters=15, random_state=42):
    """
    Preprocess emp_title feature with TF-IDF + KMeans clustering + handling missing values.
    The same transformer fitted on train is applied to test.

    Parameters:
    - train_series: pd.Series of emp_title in train set (strings, can have NaN)
    - test_series: pd.Series of emp_title in test set (strings, can have NaN)
    - n_clusters: int, number of clusters for KMeans

    Returns:
    - train_clusters: np.array of cluster labels for train data
    - test_clusters: np.array of cluster labels for test data
    """

    # 1. Handle missing values by filling with a special string
    train_filled = train_series.fillna("missing_emp_title")
    test_filled = test_series.fillna("missing_emp_title")

    # 2. Fit TF-IDF vectorizer on train and transform both train and test
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(train_filled)
    X_test_tfidf = vectorizer.transform(test_filled)

    # 3. Fit KMeans on train TF-IDF vectors
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    kmeans.fit(X_train_tfidf)

    # 4. Predict clusters for train and test
    train_clusters = kmeans.predict(X_train_tfidf)
    test_clusters = kmeans.predict(X_test_tfidf)

    return train_clusters, test_clusters



def encode_sub_grade(df_train, df_test):
    """
    Encodes the 'sub_grade' column from categorical (e.g., 'A1', 'B3') to numerical (1 to 35).
    """
    grade_mapping = {f'{grade}{num}': (ord(grade) - 65) * 5 + num
                     for grade in 'ABCDEFG'
                     for num in range(1, 6)}

    df_train['sub_grade'] = df_train['sub_grade'].map(grade_mapping)
    df_test['sub_grade'] = df_test['sub_grade'].map(grade_mapping)

    return df_train, df_test

