import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer



def select_strategy_continuous(df, features, thresholds=None):
    """
    Select the most suitable transformation strategy for continuous features based on skewness,
    percentage of outliers, and percentage of zeros.

    Parameters:
    ----------
    df : pd.DataFrame
        The input dataframe containing continuous features.
    features : list of str
        List of column names to evaluate.
    thresholds : dict, optional
        Custom thresholds to override defaults. Possible keys:
            - 'skew_high': float
            - 'skew_moderate': float
            - 'outlier_high': float
            - 'zero_threshold': float

    Returns:
    -------
    dict
        A dictionary where keys are feature names and values are dicts with:
        - 'stats': Dictionary with 'skewness', 'zero_pct', 'outlier_pct'
        - 'strategy': Suggested transformation strategy
    """

    default_thresholds = {
        'skew_high': 10.0,
        'skew_moderate': 3.0,
        'outlier_high': 0.2,
        'zero_threshold': 0.15
    }

    thresh = default_thresholds
    if thresholds:
        thresh.update(thresholds)

    strategy_dict = {}

    for col in features:
        series = df[col].dropna()

        # Calculate stats and round to 2 decimals
        skewness = round(float(series.skew()), 2)
        zero_pct = round(float((series == 0).mean()), 2)
        q_low, q_high = series.quantile([0.01, 0.99])
        outlier_pct = round(float(((series < q_low) | (series > q_high)).mean()), 2)

        stats = {
            'skewness': skewness,
            'zero_pct': zero_pct,
            'outlier_pct': outlier_pct
        }

        # Strategy decision
        if zero_pct > thresh['zero_threshold']:
            strategy = 'sqrt' if skewness > thresh['skew_moderate'] else 'winsorize'
        elif outlier_pct > thresh['outlier_high']:
            strategy = 'boxcox' if skewness > thresh['skew_high'] else 'winsorize'
        elif skewness > thresh['skew_high']:
            strategy = 'boxcox'
        elif skewness > thresh['skew_moderate']:
            strategy = 'log1p' if zero_pct > 0 else 'log'
        else:
            strategy = 'none'

        # If negative values exist and transformation is not 'none'
        if (series < 0).any() and strategy != 'none':
            strategy += '+clip(0)'

        strategy_dict[col] = {
            'stats': stats,
            'strategy': strategy
        }

    return strategy_dict



def apply_boxcox(train_df, valid_df=None, test_df=None, features=None):
    """
    Applies Box-Cox transformation on selected features using train_df only.
    Automatically clips values <= 0 to 1 (to satisfy Box-Cox requirement).

    Returns transformed dfs and fitted transformers.
    """
    train_df_trans = train_df.copy()
    valid_df_trans = valid_df.copy() if valid_df is not None else None
    test_df_trans = test_df.copy() if test_df is not None else None
    transformers = {}

    for col in features:
        pt = PowerTransformer(method='box-cox', standardize=False)

        # Clip values to minimum 1
        train_df_trans[col] = train_df_trans[col].clip(lower=1)
        if valid_df_trans is not None:
            valid_df_trans[col] = valid_df_trans[col].clip(lower=1)
        if test_df_trans is not None:
            test_df_trans[col] = test_df_trans[col].clip(lower=1)

        # Fit only on train
        train_df_trans[col] = pt.fit_transform(train_df_trans[[col]])
        if valid_df_trans is not None:
            valid_df_trans[col] = pt.transform(valid_df_trans[[col]])
        if test_df_trans is not None:
            test_df_trans[col] = pt.transform(test_df_trans[[col]])

        transformers[col] = pt

    return train_df_trans, valid_df_trans, test_df_trans, transformers




def apply_sqrt(train_df, valid_df=None, test_df=None, features=None):
    """
    Applies square root transformation to specified features across train/valid/test datasets.

    Steps:
    - Clips all values <= 0 to 0 (since sqrt is only defined for non-negative numbers).
    - Applies numpy.sqrt element-wise to each specified column.
    - Returns transformed dataframes. No fitting required (deterministic transform).

    Parameters
    ----------
    train_df : pd.DataFrame
        Training dataset.

    valid_df : pd.DataFrame, optional
        Validation dataset (default is None).

    test_df : pd.DataFrame, optional
        Test dataset (default is None).

    features : list
        List of column names to transform.

    Returns
    -------
    train_df_trans : pd.DataFrame
        Transformed training data.

    valid_df_trans : pd.DataFrame or None
        Transformed validation data (if provided).

    test_df_trans : pd.DataFrame or None
        Transformed test data (if provided).

    transform_log : dict
        Dictionary containing info on transformed features.
    """
    if features is None:
        raise ValueError("You must provide a list of features to transform.")

    train_df_trans = train_df.copy()
    valid_df_trans = valid_df.copy() if valid_df is not None else None
    test_df_trans = test_df.copy() if test_df is not None else None
    transform_log = {}

    for col in features:
        # Clip non-positive values to 0
        train_df_trans[col] = train_df_trans[col].clip(lower=0)
        train_df_trans[col] = np.sqrt(train_df_trans[col])

        if valid_df_trans is not None:
            valid_df_trans[col] = valid_df_trans[col].clip(lower=0)
            valid_df_trans[col] = np.sqrt(valid_df_trans[col])

        if test_df_trans is not None:
            test_df_trans[col] = test_df_trans[col].clip(lower=0)
            test_df_trans[col] = np.sqrt(test_df_trans[col])

        transform_log[col] = "sqrt"

    return train_df_trans, valid_df_trans, test_df_trans, transform_log


def apply_log(train_df, valid_df=None, test_df=None, features=None):
    """
    Applies log1p transformation on selected features using train_df only.
    Automatically clips values < 0 to 0 before applying log1p.

    Parameters:
    -----------
    train_df : pd.DataFrame
        Training dataframe to be transformed and fitted.
    valid_df : pd.DataFrame, optional
        Validation dataframe to be transformed.
    test_df : pd.DataFrame, optional
        Test dataframe to be transformed.
    features : list of str
        List of features to apply log1p on.

    Returns:
    --------
    Tuple of transformed train_df, valid_df, test_df.
    """
    train_df_trans = train_df.copy()
    valid_df_trans = valid_df.copy() if valid_df is not None else None
    test_df_trans = test_df.copy() if test_df is not None else None

    for col in features:
        # Clip to non-negative before log1p
        train_df_trans[col] = train_df_trans[col].clip(lower=0)
        train_df_trans[col] = np.log1p(train_df_trans[col])

        if valid_df_trans is not None:
            valid_df_trans[col] = valid_df_trans[col].clip(lower=0)
            valid_df_trans[col] = np.log1p(valid_df_trans[col])

        if test_df_trans is not None:
            test_df_trans[col] = test_df_trans[col].clip(lower=0)
            test_df_trans[col] = np.log1p(test_df_trans[col])

    return train_df_trans, valid_df_trans, test_df_trans




