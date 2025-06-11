import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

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







