# File paths

SEED = 42

DATA_PATHS = {
    'train_features': '../data/raw/loan_data_inputs_train.csv',
    'test_features': '../data/raw/loan_data_inputs_test.csv',
    'train_target': '../data/raw/loan_data_targets_train.csv',
    'test_target': '../data/raw/loan_data_targets_test.csv'
}

USELESS_FEATURES = [
    'Unnamed: 0.1', 'Unnamed: 0', 'id', 'member_id', 'url', 'zip_code'
]


