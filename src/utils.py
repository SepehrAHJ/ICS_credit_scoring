import pandas as pd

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
            print("This is a CRITICAL issue for model training and prediction. Please investigate!")
    else:
        print("Skipping feature count consistency check: 'train_features' or 'test_features' not found in loaded data.")

    print("-" * 48)