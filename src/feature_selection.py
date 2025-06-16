import numpy as np
import pandas as pd

from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.config import SEED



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



def select_features_for_linear_model_classification(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        step: int = 1
) -> tuple[pd.DataFrame, list]:
    """
    Performs Recursive Feature Elimination with Cross-Validation (RFECV)
    to select optimal features for a Logistic Regression model (classification).

    Args:
        X_train (pd.DataFrame): Scaled training features DataFrame.
        y_train (pd.Series): Training target variable.
        step (int): The number of features to remove at each iteration.

    Returns:
        tuple[pd.DataFrame, list]: A tuple containing:
            - pd.DataFrame: Training DataFrame with only the selected features.
            - list: List of selected feature names.
    """
    print("\n--- Starting Feature Selection for Linear Model (Classification) ---")

    # Estimator for linear classification
    # Using 'liblinear' solver with 'l1' penalty helps in feature selection by regularizing coefficients to zero.
    estimator = LogisticRegression(solver='liblinear', penalty='l1', max_iter=1000, random_state=SEED)

    # Scoring metric for classification. 'accuracy' is a common choice.
    # You might consider 'f1_weighted', 'roc_auc' based on your specific problem and class imbalance.
    scoring_metric = 'accuracy'

    # StratifiedKFold ensures that the proportion of target classes is maintained in each fold.
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    selector = RFECV(
        estimator=estimator,
        step=step,
        cv=cv_strategy,
        scoring=scoring_metric,
        n_jobs=-1  # Use all available CPU cores for faster computation
    )

    selector.fit(X_train, y_train)

    selected_features = X_train.columns[selector.support_]
    print(f"Optimal number of features for Linear model: {selector.n_features_}")
    print(f"Selected features for Linear model: {list(selected_features)}")

    return X_train[selected_features], list(selected_features)


def select_features_for_tree_model_classification(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        step: int = 5
) -> tuple[pd.DataFrame, list]:
    """
    Performs Recursive Feature Elimination with Cross-Validation (RFECV)
    to select optimal features for a Random Forest Classifier (tree-based classification).

    Args:
        X_train (pd.DataFrame): Training features DataFrame (no scaling needed for tree models).
        y_train (pd.Series): Training target variable.
        step (int): The number of features to remove at each iteration.
                    A larger step can speed up computation for tree models.

    Returns:
        tuple[pd.DataFrame, list]: A tuple containing:
            - pd.DataFrame: Training DataFrame with only the selected features.
            - list: List of selected feature names.
    """
    print("\n--- Starting Feature Selection for Tree-Based Model (Classification) ---")

    # Estimator for tree-based classification
    # RandomForest is robust to feature scaling and good for non-linear relationships.
    estimator = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)

    # Scoring metric for classification.
    scoring_metric = 'accuracy'

    # StratifiedKFold for classification problems
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    selector = RFECV(
        estimator=estimator,
        step=step,
        cv=cv_strategy,
        scoring=scoring_metric,
        n_jobs=-1  # Use all available CPU cores
    )

    selector.fit(X_train, y_train)

    selected_features = X_train.columns[selector.support_]
    print(f"Optimal number of features for Tree-based model: {selector.n_features_}")
    print(f"Selected features for Tree-based model: {list(selected_features)}")

    return X_train[selected_features], list(selected_features)


