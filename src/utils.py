import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import plotly.express as px
from itertools import product



def display_dataframe_shapes(data_paths: dict):
    """
    Reads CSV files from the provided paths, displays their dimensions (shape),
    and checks for consistency in row counts between feature and target files
    for both training and testing datasets.
    Also, checks for consistency in the number of features between train and test feature sets.

    Args:
        data_paths (dict): A dictionary where keys are descriptive names for the datasets
                           (e.g., 'train_features', 'test_target') and values are
                           their respective file paths (e.g., '../data/raw/file.csv').
    """
    print("--- Data File Dimensions ---")
    print("-" * 25)

    dataframes = {} # Dictionary to store loaded DataFrames

    # Loop through each file path, read the CSV, and print its shape
    for name, path in data_paths.items():
        try:
            df = pd.read_csv(path)
            dataframes[name] = df
            print(f"Shape of '{name}': {df.shape}")
        except FileNotFoundError:
            print(f"Error: File '{path}' not found. Please check the file path.")
        except Exception as e:
            print(f"Error reading file '{path}': {e}")

    print("-" * 25)

    print("\n--- Row Count Consistency Check ---")
    print("-" * 35)

    # Check consistency for training data (rows)
    if "train_features" in dataframes and "train_target" in dataframes:
        if dataframes["train_features"].shape[0] == dataframes["train_target"].shape[0]:
            print("Row counts for 'train features' and 'train target' match. ✅")
        else:
            print("Row counts for 'train features' and 'train target' DO NOT match. ❌")
    else:
        print("Skipping train data row consistency check: 'train_features' or 'train_target' not found in loaded data.")

    # Check consistency for testing data (rows)
    if "test_features" in dataframes and "test_target" in dataframes:
        if dataframes["test_features"].shape[0] == dataframes["test_target"].shape[0]:
            print("Row counts for 'test features' and 'test target' match. ✅")
        else:
            print("Row counts for 'test features' and 'test target' DO NOT match. ❌")
    else:
        print("Skipping test data row consistency check: 'test_features' or 'test_target' not found in loaded data.")

    print("-" * 35)

    # NEW CHECK: Feature Count Consistency between Train and Test
    print("\n--- Feature Count Consistency between Train and Test ---")
    print("-" * 48)

    if "train_features" in dataframes and "test_features" in dataframes:
        train_cols = dataframes["train_features"].shape[1]
        test_cols = dataframes["test_features"].shape[1]

        if train_cols == test_cols:
            print("Number of features in 'train_features' and 'test_features' match. ✅")
        else:
            print(f"Number of features in 'train_features' ({train_cols}) and 'test_features' ({test_cols}) DO NOT match! ❌")
            print("This is a CRITICAL issue for model training and prediction.")
    else:
        print("Skipping feature count consistency check: 'train_features' or 'test_features' not found in loaded data.")

    print("-" * 48)


# utils.py

# utils.py

def compare_dataframe_columns(df1, df2):
    """
    Compare the columns of two pandas DataFrames.

    Parameters:
        df1 (pd.DataFrame): The first dataframe (e.g., train)
        df2 (pd.DataFrame): The second dataframe (e.g., test)

    Returns:
        common_columns (list): Columns that are present in both dataframes, in the order of df1
        different_columns (list): Columns that are in one dataframe but not the other, with df1's order first
    """
    # Common columns (preserve order of df1)
    common_columns = [col for col in df1.columns if col in df2.columns]

    # Columns only in df1
    only_in_df1 = [col for col in df1.columns if col not in df2.columns]

    # Columns only in df2 (preserve df2 order)
    only_in_df2 = [col for col in df2.columns if col not in df1.columns]

    # Combine for total difference
    different_columns = only_in_df1 + only_in_df2

    return common_columns, different_columns


def md_pattern_missing_only(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyzes missing data patterns in a DataFrame, showing only the *missing* features for each pattern.
    """
    binary_mat = (~df.isna()).astype(int)
    pattern_to_features = {}
    for _, row in binary_mat.drop_duplicates().iterrows():
        missing_cols = [col for col, value in row.items() if value == 0]
        pattern_key = tuple(row.values)
        pattern_to_features[pattern_key] = ', '.join(missing_cols) if missing_cols else 'None'
    binary_mat['Pattern_Key'] = [tuple(row) for row in binary_mat[df.columns].values]
    pattern_groups_df = binary_mat.groupby('Pattern_Key').size().reset_index(name='Count')
    pattern_groups_df['Missing_Features'] = pattern_groups_df['Pattern_Key'].map(pattern_to_features)
    pattern_groups_df['MissCount'] = pattern_groups_df['Pattern_Key'].apply(lambda x: x.count(0))
    result_df = pattern_groups_df[['Missing_Features', 'Count', 'MissCount']]
    result_df = result_df.sort_values(['MissCount', 'Count'], ascending=[True, False])
    total_missing_per_col = df.isna().sum()
    total_missing_overall = total_missing_per_col.sum()
    summary_features = [f"{col}: {total_missing_per_col[col]}" for col in df.columns if total_missing_per_col[col] > 0]
    total_features_str = ', '.join(summary_features) if summary_features else 'None'
    total_row = pd.DataFrame([{
        'Missing_Features': total_features_str,
        'Count': len(df),
        'MissCount': total_missing_overall
    }])
    final_result = pd.concat([result_df, total_row], ignore_index=True)
    return final_result


def compute_influx_from_summary(
    summary_df: pd.DataFrame,
    features: list[str],
    threshold: float = 0.6
) -> float:
    """
    Computes the influx ratio for a specific group of missing features
    using a summary DataFrame from md_pattern_missing_only, and prints if it's good or bad.

    Parameters:
    - summary_df (pd.DataFrame): The output DataFrame from md_pattern_missing_only
    - features (list[str]): The list of missing features to evaluate influx for
    - threshold (float): Threshold to determine if the influx ratio is acceptable

    Returns:
    - float: Influx ratio (values between 0 and 1)
    """
    features_set = set(f.strip() for f in features)
    total_group_missing = 0
    total_group_missing_and_others_observed = 0

    for _, row in summary_df.iterrows():
        missing_feats = row['Missing_Features']
        count = row['Count']

        if missing_feats == 'None':
            continue

        row_feats_set = set(f.strip() for f in missing_feats.split(','))

        if row_feats_set.issuperset(features_set):
            total_group_missing += count
            if row_feats_set == features_set:
                total_group_missing_and_others_observed += count

    if total_group_missing == 0:
        influx_ratio = 0.0
    else:
        influx_ratio = total_group_missing_and_others_observed / total_group_missing

    if influx_ratio >= threshold:
        print(f"✅ Good influx ({influx_ratio:.2f}) for features: {features}")
    else:
        print(f"❌ Bad influx ({influx_ratio:.2f}) for features: {features}")

    return influx_ratio


def get_styled_missing_summary(df, missing_summary_func, caption="Missing Data Patterns (Styled)"):
    """
    Generate a styled summary of missing data patterns for Jupyter display.

    Parameters
    ----------
    df : pd.DataFrame
        The input dataset to analyze for missing data patterns.

    missing_summary_func : callable
        Function to compute the summary DataFrame (e.g. md_pattern_missing_only).

    caption : str, optional
        Title to display on top of the styled output.

    Returns
    -------
    pd.io.formats.style.Styler
        A styled pandas Styler object for Jupyter rendering.
    """
    summary_df = missing_summary_func(df)

    styled = summary_df.style \
        .background_gradient(subset=['Count'], cmap='Blues', low=0.1, high=0.9) \
        .background_gradient(subset=['MissCount'], cmap='Oranges', low=0.1, high=0.9) \
        .apply(
        lambda x: ['background-color: lightgray' if x.name == summary_df.index[-1] else '' for _ in x],
        axis=1
    ) \
        .set_caption(caption) \
        .set_properties(**{
        'text-align': 'left',
        'white-space': 'pre-wrap',
        'line-height': '1.5em',
        'max-width': '500px'
    })

    return styled



def check_distribution(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Displays and returns the frequency distribution of a given column, including NaN values.

    Args:
        df (pd.DataFrame): The input DataFrame.
        column (str): The column name to analyze.

    Returns:
        pd.DataFrame: A DataFrame showing each unique value (including NaN) and its frequency, sorted descending.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")

    value_counts = df[column].value_counts(dropna=False).reset_index()
    value_counts.columns = ['Value', 'Frequency']
    value_counts = value_counts.sort_values(by='Frequency', ascending=False).reset_index(drop=True)

    null_count = df[column].isna().sum()
    total_count = len(df)

    print(f"\n📊 Frequency distribution for column: '{column}'\n")
    print(value_counts)
    print("\nℹ️ Summary:")
    print(f"- Total rows: {total_count}")
    print(f"- Missing (NaN) values: {null_count} ({round((null_count / total_count) * 100, 4)}%)")

    return value_counts


def get_rare_categories(series, threshold=0.015):
    """
    Finds categories in a categorical series with frequency below threshold.
    Returns list of rare categories.
    """
    freq = series.value_counts(normalize=True)
    rare_cats = freq[freq < threshold].index.tolist()
    return rare_cats


def check_feature_consistency(df_train, df_valid, df_test):
    train_cols = df_train.columns
    valid_cols = df_valid.columns
    test_cols = df_test.columns

    if (train_cols.equals(valid_cols)) and (train_cols.equals(test_cols)):
        print("✅ All datasets have identical features in the same order.")
    else:
        print("❌ Datasets do NOT have consistent features.")

        if not train_cols.equals(valid_cols):
            print("🔹 Train vs Valid mismatch:")
            print("  Only in Train:", set(train_cols) - set(valid_cols))
            print("  Only in Valid:", set(valid_cols) - set(train_cols))

        if not train_cols.equals(test_cols):
            print("🔹 Train vs Test mismatch:")
            print("  Only in Train:", set(train_cols) - set(test_cols))
            print("  Only in Test:", set(test_cols) - set(train_cols))


def plot_target_distribution(df):
    """
    Plot the distribution of the binary target variable in a credit scoring context.

    Parameters:
    ----------
    df : pd.DataFrame
        A DataFrame that must include a 'target' column (0 = Bad, 1 = Good).

    Returns:
    -------
    None
    """
    plt.figure(figsize=(6, 4))
    sns.countplot(x='target', data=df, hue='target', palette='Set1', legend=False)
    plt.title('Distribution of Target Variable (Credit Scoring)')
    plt.xlabel('Target (0 = Bad, 1 = Good)')
    plt.ylabel('Count')
    plt.xticks([0, 1], ['Bad', 'Good'])
    plt.show()

def plot_numeric_distributions(df, max_cols=3, min_unique=10, figsize=(15, 4), title_fontsize=34):
    """
    Plots distribution (histograms) of numeric features with more than `min_unique` unique values.

    Parameters:
    - df: pandas DataFrame (X_train, not including target)
    - max_cols: number of plots per row in the grid
    - min_unique: min unique values a column must have to be plotted
    - figsize: size of each individual subplot
    - title_fontsize: font size for subplot titles
    """
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    selected_cols = [col for col in numeric_cols if df[col].nunique() > min_unique]

    n = len(selected_cols)
    if n == 0:
        print("No numeric columns with sufficient unique values found.")
        return

    n_rows = int(np.ceil(n / max_cols))

    fig, axes = plt.subplots(n_rows, max_cols, figsize=(figsize[0]*max_cols, figsize[1]*n_rows))
    axes = axes.flatten() if n > 1 else [axes]

    for i, col in enumerate(selected_cols):
        sns.histplot(df[col].dropna(), kde=True, bins=30, ax=axes[i])
        axes[i].set_title(col, fontsize=title_fontsize)
        axes[i].set_xlabel("")
        axes[i].set_ylabel("")

    # Remove any empty subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()



import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import math
import numpy as np

def plot_kde_by_target(df: pd.DataFrame, cols: list, target_col: str = 'target') -> None:
    plt.style.use('seaborn-v0_8-darkgrid')

    valid_cols = []
    for col in cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            print(f"Skipping '{col}' (non-numeric)")
            continue
        series = df[col].copy()
        if series.isna().any():
            print(f"Feature '{col}' contains missing values. Filling with median.")
            series = series.fillna(series.median())
            df[col] = series
        if series.nunique() <= 1:
            print(f"Skipping '{col}' (constant values)")
            continue
        valid_cols.append(col)

    if not valid_cols:
        print("No valid columns to plot.")
        return

    n_cols = 2
    n_rows = math.ceil(len(valid_cols) / n_cols)
    fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(16, n_rows * 4))

    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    else:
        axes = np.array(axes).flatten()

    for i, col in enumerate(valid_cols):
        if i >= len(axes):
            print(f"Warning: More valid columns ({len(valid_cols)}) than available axes ({len(axes)}). Stopping.")
            break
        sns.kdeplot(
            data=df,
            x=col,
            hue=target_col,
            fill=True,
            common_norm=False,
            palette=['#1f77b4', '#FF6B6B'],
            alpha=0.5,
            ax=axes[i]
        )
        axes[i].set_title(f'Distribution of {col} by {target_col}', fontsize=12)
        axes[i].set_xlabel(col, fontsize=10)
        axes[i].set_ylabel('Density', fontsize=10)
        axes[i].legend(title=target_col, labels=['Class 0', 'Class 1'])

    for j in range(len(valid_cols), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()



def plot_boxplots_by_target(df: pd.DataFrame, cols: list, target_col: str = 'target') -> None:
    """
    Plots Boxplots for given numeric columns with respect to the binary target variable,
    in a grid layout.

    Parameters:
    ----------
    df : pd.DataFrame
        The input DataFrame containing features and the target column.
    cols : list
        List of numeric column names to be plotted.
    target_col : str, optional
        Name of the binary target column. Default is 'target'.

    Raises:
    ------
    ValueError:
        If the target column contains values other than 0 and 1.
    """
    import math

    # Plot style
    plt.style.use('seaborn-v0_8-darkgrid')
    n_cols = 2
    n_rows = math.ceil(len(cols) / n_cols)
    fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(16, n_rows * 4))
    axes = axes.flatten()

    # Check target values
    if not df[target_col].isin([0, 1]).all():
        raise ValueError("Target column must contain only 0 and 1.")

    for i, col in enumerate(cols):
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

        sns.boxplot(
            data=df,
            x=target_col,
            y=col,
            palette=['#1f77b4', '#FF6B6B'],
            ax=axes[i]
        )
        axes[i].set_title(f'Boxplot of {col} by {target_col}', fontsize=12)
        axes[i].set_xlabel(target_col)
        axes[i].set_ylabel(col)

    # Remove empty subplots if any
    for j in range(len(cols), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()


import matplotlib.pyplot as plt
import seaborn as sns
import math

def plot_countplots_by_target(df: pd.DataFrame, cols: list, target_col: str = 'target') -> None:
    """
    Plots countplots for a list of categorical columns,
    separated by the binary target variable.

    Parameters:
    ----------
    df : pd.DataFrame
        Input DataFrame containing features and target.
    cols : list
        List of categorical column names to plot.
    target_col : str, optional
        Name of the target column. Default is 'target'.

    Notes:
    ------
    For large number of categories, plots might be crowded.
    Adjust figsize or plotting parameters if needed.
    """
    n_cols = 3
    n_rows = math.ceil(len(cols) / n_cols)
    fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(18, n_rows * 5))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        sns.countplot(
            data=df,
            x=col,
            hue=target_col,
            palette='Set2',
            ax=axes[i]
        )
        axes[i].set_title(f'Countplot of {col} by {target_col}', fontsize=12)
        axes[i].set_xlabel(col, fontsize=10)
        axes[i].set_ylabel('Count', fontsize=10)
        axes[i].legend(title=target_col)

        if df[col].nunique() > 6:
            axes[i].tick_params(axis='x', rotation=45)

    for j in range(len(cols), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()


def plot_pairplot(df, features, target='target', sample_size=300):
    """
    Plot pairplot for selected features along with the target variable.

    Parameters:
    -----------
    df : pandas.DataFrame
        The dataframe containing the data.
    features : list of str
        List of feature column names to include in the pairplot.
    target : str, optional (default='target')
        The name of the target column for hue coloring.
    sample_size : int, optional (default=300)
        Number of samples to randomly select for plotting to improve performance.

    Returns:
    --------
    None
    """
    # Add target to features list if not already included
    if target not in features:
        features = features + [target]

    # Sample data for faster plotting if dataset is large
    if len(df) > sample_size:
        sample_df = df[features].sample(sample_size, random_state=42)
    else:
        sample_df = df[features]

    # Plot pairplot with target as hue
    sns.pairplot(sample_df, hue=target, palette='coolwarm', plot_kws={'alpha': 0.6, 's': 20})
    plt.show()


def plot_features_over_time(df, features):
    """
    Plots groupby mean time trends for each feature in a simple, individual loop.

    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing 'issue_d_date' and target features.
    features : list of str
        Features to plot.

    Returns:
    --------
    None
    """
    for feature in features:
        df.groupby('issue_d_date')[feature].mean().plot(figsize=(12, 4))
        plt.title(f"Average {feature} Over Time")
        plt.xlabel("Issue Date")
        plt.ylabel(f"Average {feature}")
        plt.grid(True)
        plt.show()




def plot_distribution_comparison_side_by_side(df_before, df_after, features, bins=100, method_name=""):
    """
    Plots KDE (density) of each feature before and after transformation with synchronized axis scales.

    Parameters:
    -----------
    df_before : pd.DataFrame
        DataFrame containing original features.
    df_after : pd.DataFrame
        DataFrame after transformation.
    features : list
        List of feature names.
    bins : int, optional
        Number of bins for histogram (default: 100).
    method_name : str, optional
        Name of the transformation method (e.g., 'Winsorize', 'ClipThenLog') for plot titles.

    Returns:
    --------
    None
        Displays side-by-side plots with synchronized axes.
    """
    n = len(features)
    fig, axes = plt.subplots(n, 2, figsize=(12, 4 * n))

    if n == 1:
        axes = np.array([axes])  # Ensure axes is 2D for consistency

    for i, col in enumerate(features):
        # Compute x-axis limits (min/max across before and after with padding)
        x_min = float(min(df_before[col].min(), df_after[col].min()))
        x_max = float(max(df_before[col].max(), df_after[col].max()))
        x_pad = (x_max - x_min) * 0.05  # 5% padding
        x_limits = (x_min - x_pad, x_max + x_pad)

        # Plot histograms and KDEs
        before_hist = sns.histplot(df_before[col], kde=True, bins=bins, ax=axes[i, 0], color='steelblue')
        after_hist = sns.histplot(df_after[col], kde=True, bins=bins, ax=axes[i, 1], color='darkorange')

        # Compute y-axis limits (max KDE density across both plots)
        before_kde = before_hist.get_lines()[0].get_ydata()
        after_kde = after_hist.get_lines()[0].get_ydata()
        y_max = float(max(before_kde.max(), after_kde.max()))
        y_limits = (0, y_max * 1.05)  # 5% padding above max density

        # Set synchronized axis limits
        axes[i, 0].set_xlim(x_limits)
        axes[i, 1].set_xlim(x_limits)
        axes[i, 0].set_ylim(y_limits)
        axes[i, 1].set_ylim(y_limits)

        # Customize titles and labels
        axes[i, 0].set_title(f"{col} - Before")
        axes[i, 0].set_xlabel(col)
        axes[i, 0].grid(True)

        axes[i, 1].set_title(f"{col} - After ({method_name})")
        axes[i, 1].set_xlabel(col)
        axes[i, 1].grid(True)

    plt.tight_layout()
    plt.show()



def plot_discrete_distribution_comparison(df_before, df_after, features, method_name=""):
    """
    Plots side-by-side histograms for discrete numeric features before and after transformation with synchronized axis scales.

    Parameters:
    -----------
    df_before : pd.DataFrame
        DataFrame containing original (pre-transformation) values.
    df_after : pd.DataFrame
        DataFrame containing transformed values.
    features : list
        List of feature names to plot.
    method_name : str, optional
        Name of the transformation method (e.g., 'Winsorize', 'Sqrt') for title annotations.

    Returns:
    --------
    None
        Displays side-by-side histograms with synchronized axes.
    """
    n = len(features)
    fig, axes = plt.subplots(n, 2, figsize=(12, 4 * n))

    if n == 1:
        axes = np.array([axes])  # Ensure axes is 2D for consistency

    for i, col in enumerate(features):
        # Compute combined min/max for consistent bins and x-axis limits
        min_val = float(min(df_before[col].min(), df_after[col].min()))
        max_val = float(max(df_before[col].max(), df_after[col].max()))
        x_pad = (max_val - min_val) * 0.05 if max_val != min_val else 0.1  # 5% padding or small offset
        x_limits = (min_val - x_pad, max_val + x_pad)

        # Set bins for discrete values (same for both plots)
        if max_val - min_val < 20:  # For small ranges, use integer bins
            bins = np.arange(int(min_val) - 0.5, int(max_val) + 1.5, 1)
        else:  # For larger ranges, use reasonable number of bins
            bins = np.linspace(min_val, max_val, 30)

        # Plot histograms
        before_hist = sns.histplot(df_before[col], bins=bins, discrete=True, ax=axes[i, 0], color='steelblue')
        after_hist = sns.histplot(df_after[col], bins=bins, discrete=True, ax=axes[i, 1], color='darkorange')

        # Compute y-axis limits (max count across both histograms)
        before_counts = before_hist.patches
        after_counts = after_hist.patches
        before_max = max([patch.get_height() for patch in before_counts], default=0)
        after_max = max([patch.get_height() for patch in after_counts], default=0)
        y_max = float(max(before_max, after_max))
        y_limits = (0, y_max * 1.05)  # 5% padding above max count

        # Set synchronized axis limits
        axes[i, 0].set_xlim(x_limits)
        axes[i, 1].set_xlim(x_limits)
        axes[i, 0].set_ylim(y_limits)
        axes[i, 1].set_ylim(y_limits)

        # Customize titles and labels
        axes[i, 0].set_title(f"{col} - Before")
        axes[i, 0].set_xlabel(col)
        axes[i, 0].grid(True)

        axes[i, 1].set_title(f"{col} - After ({method_name})")
        axes[i, 1].set_xlabel(col)
        axes[i, 1].grid(True)

    plt.tight_layout()
    plt.show()


def generate_param_grid(param_dict):
    keys = list(param_dict.keys())
    values = list(param_dict.values())
    all_combinations = list(product(*values))

    param_grid = []
    for combination in all_combinations:
        params = dict(zip(keys, combination))
        param_grid.append(params)

    return param_grid



def summarize_model_metrics(trainers_list):
    """
    Summarize key metrics from a list of trained model trainers.

    Parameters:
        trainers_list (list): List of trained model trainer instances (BaseModelTrainer or subclass)

    Returns:
        pd.DataFrame: Summary table of important metrics for all models
    """
    records = []
    for trainer in trainers_list:
        metrics = trainer.best_metrics
        model_name = trainer.model_name
        records.append({
            "Model": model_name,
            "Train F1": metrics.get("train_f1"),
            "Valid F1": metrics.get("valid_f1"),
            "Train Precision": metrics.get("train_precision"),
            "Valid Precision": metrics.get("valid_precision"),
            "Train Recall": metrics.get("train_recall"),
            "Valid Recall": metrics.get("valid_recall"),
            "Train AUC": metrics.get("train_auc"),
            "Valid AUC": metrics.get("valid_auc"),
            "Train LogLoss": metrics.get("train_log_loss"),
            "Valid LogLoss": metrics.get("valid_log_loss"),
            "Test AUC": metrics.get("test_auc", None),  # In case evaluated on test set
            "Test F1": metrics.get("test_f1", None),
        })

    df_summary = pd.DataFrame(records)
    return df_summary.sort_values(by="Valid AUC", ascending=False)





