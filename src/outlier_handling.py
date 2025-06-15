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


def select_strategy_discrete(df, features, thresholds={}):
    """
    Determine an appropriate outlier handling and transformation strategy
    for discrete numeric features.

    Parameters:
    -----------
    df : pd.DataFrame
        The input dataframe (used to compute statistics only).
    features : list of str
        List of discrete numeric feature names to analyze.
    thresholds : dict, optional
        Custom thresholds to override the defaults. Supported keys:
            - 'zero_ratio_thresh': float (default=0.3)
                Minimum proportion of zeros to consider a feature zero-inflated.
            - 'rare_value_thresh': float (default=0.01)
                Frequency below which values are considered rare.
            - 'outlier_quantile': float (default=0.99)
                Quantile threshold to detect upper outliers.
            - 'max_categories': int (default=20)
                Maximum allowed unique values before grouping is recommended.

    Returns:
    --------
    dict
        Dictionary mapping each feature to:
            - 'strategy': Suggested handling strategy (e.g., 'zero_inflated', 'quantile_group', 'winsorize').
            - 'stats': Dictionary of basic statistics used for decision-making.
    """

    # Default thresholds
    defaults = {
        'zero_ratio_thresh': 0.3,
        'rare_value_thresh': 0.01,
        'outlier_quantile': 0.99,
        'max_categories': 20
    }
    # Merge custom thresholds if provided
    thresh = {**defaults, **thresholds}

    strategy_report = {}

    for feature in features:
        # Compute basic statistics
        value_counts = df[feature].value_counts(normalize=True)
        zero_ratio = (df[feature] == 0).mean()
        n_unique = df[feature].nunique()
        upper_outlier = df[feature].quantile(thresh['outlier_quantile'])

        # Decide strategy based on feature characteristics
        if zero_ratio > thresh['zero_ratio_thresh']:
            strategy = 'zero_inflated'
        elif n_unique > thresh['max_categories']:
            strategy = 'quantile_group'
        else:
            strategy = 'winsorize'

        # Aggregate stats for reporting
        stats = {
            'zero_ratio': zero_ratio,
            'n_unique': n_unique,
            'upper_outlier': upper_outlier,
            'most_common': value_counts.idxmax(),
            'most_common_ratio': value_counts.max()
        }

        strategy_report[feature] = {
            'strategy': strategy,
            'stats': stats
        }

    return strategy_report


def select_strategy_ordinal(df, features, thresholds={}):
    """
    Select outlier handling strategy for ordinal features already converted to numeric.

    Parameters:
    -----------
    df : pd.DataFrame
        Training dataset (used only for computing statistics).
    features : list
        List of ordinal numeric features.
    thresholds : dict, optional
        Custom thresholds to override defaults.

    Returns:
    --------
    dict
        Dictionary with proposed strategy and statistics for each feature.
    """
    # Default thresholds
    defaults = {
        'outlier_thresh': 0.01,  # Outlier percentage threshold for triggering winsorize
        'skew_thresh': 1.0,  # Skewness threshold for transformation
        'min_unique': 5  # Minimum unique values for further analysis
    }
    thresh = {**defaults, **thresholds}

    strategy_report = {}

    for feature in features:
        # Compute statistics
        n_unique = df[feature].nunique()
        skewness = float(df[feature].skew())
        q1, q3 = df[feature].quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_pct = float(((df[feature] < (q1 - 1.5 * iqr)) |
                             (df[feature] > (q3 + 1.5 * iqr))).mean())

        # Determine strategy
        if n_unique < thresh['min_unique']:
            strategy = 'one_hot'
        elif outlier_pct > thresh['outlier_thresh']:
            strategy = 'winsorize'
        elif abs(skewness) > thresh['skew_thresh']:
            strategy = 'log' if skewness > 0 else 'boxcox'
        else:
            strategy = 'None'

        # Collect statistics with rounded values
        stats = {
            'n_unique': n_unique,
            'skewness': round(skewness, 2),
            'outlier_pct': round(outlier_pct, 2),
            'q1': q1,
            'q3': q3
        }

        strategy_report[feature] = {
            'strategy': strategy,
            'stats': stats
        }

    return strategy_report


def select_strategy_ratio_percent(df, features, thresholds={}):
    """
    Select outlier handling strategy for ratio and percentage features.

    Parameters:
    -----------
    df : pd.DataFrame
        Training dataset.
    features : list
        List of ratio/percentage features.
    thresholds : dict, optional
        Custom thresholds to override defaults.

    Returns:
    --------
    dict
        Dictionary with proposed strategy, statistics, and bounds for each feature.
    """
    # Default thresholds
    defaults = {
        'lower_bound': 0,  # Reasonable lower bound
        'upper_bound': 100,  # Reasonable upper bound
        'outlier_thresh': 0.01,  # Percentage of points outside bounds
        'skew_thresh': 1.5,  # Skewness threshold for transformation
        'zero_thresh': 0.1  # Threshold for percentage of zeros
    }
    thresh = {**defaults, **thresholds}

    strategy_report = {}

    for feature in features:
        # Compute statistics
        below_min = float((df[feature] < thresh['lower_bound']).mean())
        above_max = float((df[feature] > thresh['upper_bound']).mean())
        zero_pct = float((df[feature] == 0).mean())
        skewness = float(df[feature].skew())
        mean = float(df[feature].mean())
        std = float(df[feature].std())

        # Determine strategy
        if above_max > thresh['outlier_thresh'] or below_min > thresh['outlier_thresh']:
            strategy = 'clip_then_log'
        elif zero_pct > thresh['zero_thresh']:
            strategy = 'log1p'
        elif abs(skewness) > thresh['skew_thresh']:
            strategy = 'log' if skewness > 0 else 'boxcox'
        else:
            strategy = 'None'

        # Collect statistics with rounded values
        stats = {
            'below_min_pct': round(below_min, 2),
            'above_max_pct': round(above_max, 2),
            'zero_pct': round(zero_pct, 2),
            'skewness': round(skewness, 2),
            'mean': round(mean, 2),
            'std': round(std, 2)
        }

        strategy_report[feature] = {
            'strategy': strategy,
            'stats': stats,
            'bounds': (thresh['lower_bound'], thresh['upper_bound'])
        }

    return strategy_report



def select_strategy_risk_indicators(df, features, thresholds={}):
    """
    Select outlier handling strategy for risk indicator features.

    Parameters:
    -----------
    df : pd.DataFrame
        Training dataset used for computing statistics.
    features : list
        List of risk indicator features.
    thresholds : dict, optional
        Custom thresholds to override defaults.

    Returns:
    --------
    dict
        Dictionary with proposed strategy and statistics for each feature.
    """
    # Default thresholds
    defaults = {
        'outlier_thresh': 0.01,  # Percentage of outliers for triggering winsorize
        'skew_thresh': 1.5,  # Skewness threshold for transformation
        'zero_thresh': 0.1  # Threshold for percentage of zeros
    }
    thresh = {**defaults, **thresholds}

    strategy_report = {}

    for feature in features:
        # Compute statistics
        q1, q3 = df[feature].quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_pct = float(((df[feature] < (q1 - 1.5 * iqr)) |
                             (df[feature] > (q3 + 1.5 * iqr))).mean())
        zero_pct = float((df[feature] == 0).mean())
        skewness = float(df[feature].skew())
        mean = float(df[feature].mean())
        std = float(df[feature].std())

        # Determine strategy
        if outlier_pct > thresh['outlier_thresh']:
            strategy = 'winsorize'
        elif zero_pct > thresh['zero_thresh']:
            strategy = 'log1p'
        elif abs(skewness) > thresh['skew_thresh']:
            strategy = 'log' if skewness > 0 else 'boxcox'
        else:
            strategy = 'None'

        # Collect statistics with rounded values
        stats = {
            'outlier_pct': round(outlier_pct, 2),
            'zero_pct': round(zero_pct, 2),
            'skewness': round(skewness, 2),
            'mean': round(mean, 2),
            'std': round(std, 2),
            'q1': round(q1, 2),
            'q3': round(q3, 2)
        }

        strategy_report[feature] = {
            'strategy': strategy,
            'stats': stats
        }

    return strategy_report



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



def apply_winsorize(train_df, valid_df, test_df, features, limits=(0.01, 0.01)):
    """
    Apply Winsorizing transformation to specified features in train, valid, and test datasets.

    Parameters:
    -----------
    train_df : pd.DataFrame
        Training dataset.
    valid_df : pd.DataFrame
        Validation dataset.
    test_df : pd.DataFrame
        Test dataset.
    features : list
        List of feature names to apply Winsorizing.
    limits : tuple, optional
        Lower and upper percentile limits for Winsorizing (default: (0.01, 0.01) for 1% and 99%).

    Returns:
    --------
    train_df : pd.DataFrame
        Transformed training dataset.
    valid_df : pd.DataFrame
        Transformed validation dataset.
    test_df : pd.DataFrame
        Transformed test dataset.
    winsorize_params : dict
        Dictionary of lower and upper bounds for each feature.
    """
    # Initialize dictionary to store Winsorizing bounds
    winsorize_params = {}

    # Copy dataframes to avoid modifying originals
    train_df = train_df.copy()
    valid_df = valid_df.copy()
    test_df = test_df.copy()

    for col in features:
        # Calculate lower and upper bounds based on training data percentiles
        lower_bound = train_df[col].quantile(limits[0])
        upper_bound = train_df[col].quantile(1 - limits[1])

        # Store bounds for reproducibility
        winsorize_params[col] = {'lower': lower_bound, 'upper': upper_bound}

        # Apply Winsorizing to training, validation, and test sets
        train_df[col] = np.clip(train_df[col], lower_bound, upper_bound)
        valid_df[col] = np.clip(valid_df[col], lower_bound, upper_bound)
        test_df[col] = np.clip(test_df[col], lower_bound, upper_bound)

    return train_df, valid_df, test_df, winsorize_params


def apply_clip_then_log(train_df, valid_df, test_df, features, strategy_report, epsilon=1e-6):
    """
    Apply clip-then-log transformation to specified ratio/percentage features.

    Parameters:
    -----------
    train_df : pd.DataFrame
        Training dataset.
    valid_df : pd.DataFrame
        Validation dataset.
    test_df : pd.DataFrame
        Test dataset.
    features : list
        List of feature names to apply clip-then-log transformation.
    strategy_report : dict
        Dictionary containing bounds for each feature (from select_strategy_ratio_percent).
    epsilon : float, optional
        Small constant to ensure positive values for log transformation (default: 1e-6).

    Returns:
    --------
    train_df : pd.DataFrame
        Transformed training dataset.
    valid_df : pd.DataFrame
        Transformed validation dataset.
    test_df : pd.DataFrame
        Transformed test dataset.
    transform_params : dict
        Dictionary of transformation parameters (bounds and shift constants) for each feature.
    """
    # Initialize dictionary to store transformation parameters
    transform_params = {}

    # Copy dataframes to avoid modifying originals
    train_df = train_df.copy()
    valid_df = valid_df.copy()
    test_df = test_df.copy()

    for col in features:
        # Get bounds from strategy report
        lower_bound, upper_bound = strategy_report[col]['bounds']

        # Compute minimum value in training data to handle negative values
        min_value = float(train_df[col].min())
        shift = 0.0
        if min_value <= 0:
            shift = -min_value + epsilon  # Shift to make all values positive

        # Clip values to bounds and apply log transformation
        train_df[col] = np.log(np.clip(train_df[col] + shift, lower_bound + shift, upper_bound + shift))
        valid_df[col] = np.log(np.clip(valid_df[col] + shift, lower_bound + shift, upper_bound + shift))
        test_df[col] = np.log(np.clip(test_df[col] + shift, lower_bound + shift, upper_bound + shift))

        # Store transformation parameters
        transform_params[col] = {
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'shift': round(shift, 2)
        }

    return train_df, valid_df, test_df, transform_params





