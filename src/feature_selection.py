from sklearn.feature_selection import VarianceThreshold
import pandas as pd



def remove_low_variance_features(df_train, df_valid, df_test, target_col, threshold=0.01, exclude_columns=None):
    """
    Remove low variance features from train, valid, and test dataframes based on train data variance.

    Parameters:
    - df_train, df_valid, df_test: pandas DataFrame, input datasets with target column
    - target_col: str, name of the target column
    - threshold: float, variance threshold to remove features

    Returns:
    - df_train_sel, df_valid_sel, df_test_sel: DataFrames with low variance features removed and target column re-attached
    """

    if exclude_columns is None:
        exclude_columns = []

    X_train = df_train.drop(columns=[target_col])

    # Remove excluded columns from feature set before fitting selector
    X_train_filtered = X_train.drop(columns=exclude_columns, errors='ignore')

    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X_train_filtered)

    selected_features = X_train_filtered.columns[selector.get_support()].tolist()

    # Add back the excluded columns forcibly
    selected_features += exclude_columns

    # Make sure columns exist in df_train (in case exclude_columns has non-existing columns)
    selected_features = [col for col in selected_features if col in df_train.columns]

    df_train_new = df_train[selected_features + [target_col]]
    df_valid_new = df_valid[selected_features + [target_col]]
    df_test_new = df_test[selected_features + [target_col]]

    return df_train_new, df_valid_new, df_test_new


