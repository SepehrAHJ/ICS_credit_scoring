
SEED = 42

DATA_PATHS = {
    'train_features': '../data/raw/loan_data_inputs_train.csv',
    'test_features': '../data/raw/loan_data_inputs_test.csv',
    'train_target': '../data/raw/loan_data_targets_train.csv',
    'test_target': '../data/raw/loan_data_targets_test.csv'
}

USELESS_FEATURES = [
    'unnamed_0_1',
    'unnamed_0',
    'id',
    'member_id',
    'url',
    'zip_code',
    'title',
    'desc',
]


LEAKAGE_SURE = [
    'loan_status',
    'out_prncp',
    'out_prncp_inv',
    'total_pymnt',
    'total_pymnt_inv',
    'total_rec_prncp',
    'total_rec_int',
    'total_rec_late_fee',
    'recoveries',
    'collection_recovery_fee',
    'last_pymnt_d',
    'last_pymnt_amnt',
    'next_pymnt_d',
    'last_credit_pull_d',
    'mths_since_issue_d'
]


LEAKAGE_POTENTIAL = [
    'collections_12_mths_ex_med',
    'acc_now_delinq',
    'delinq_amnt'
]


