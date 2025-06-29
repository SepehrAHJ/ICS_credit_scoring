import os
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
    'loan_status_charged_off',
    'loan_status_current',
    'loan_status_default',
    'loan_status_does_not_meet_the_credit_policy_status_charged_off',
    'loan_status_does_not_meet_the_credit_policy_status_fully_paid',
    'loan_status_fully_paid',
    'loan_status_in_grace_period',
    'loan_status_late_16_30_days',
    'loan_status_late_31_120_days',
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


# retained features: keys and removed features: values
redundant_features_map = {
    'sub_grade': [
        'grade',
        'grade_a', 'grade_b', 'grade_c', 'grade_d', 'grade_e', 'grade_f', 'grade_g',
        'sub_grade_a1', 'sub_grade_a2', 'sub_grade_a3', 'sub_grade_a4', 'sub_grade_a5',
        'sub_grade_b1', 'sub_grade_b2', 'sub_grade_b3', 'sub_grade_b4', 'sub_grade_b5',
        'sub_grade_c1', 'sub_grade_c2', 'sub_grade_c3', 'sub_grade_c4', 'sub_grade_c5',
        'sub_grade_d1', 'sub_grade_d2', 'sub_grade_d3', 'sub_grade_d4', 'sub_grade_d5',
        'sub_grade_e1', 'sub_grade_e2', 'sub_grade_e3', 'sub_grade_e4', 'sub_grade_e5',
        'sub_grade_f1', 'sub_grade_f2', 'sub_grade_f3', 'sub_grade_f4', 'sub_grade_f5',
        'sub_grade_g1', 'sub_grade_g2', 'sub_grade_g3', 'sub_grade_g4', 'sub_grade_g5'
    ],
    'term_int': ['term'],
    'emp_length': ['emp_length_int'],
    'issue_d_date': ['issue_d'],
    'earliest_cr_line_date': ['earliest_cr_line', 'mths_since_earliest_cr_line'],
    'home_ownership': [
        'home_ownership_any', 'home_ownership_mortgage', 'home_ownership_none',
        'home_ownership_other', 'home_ownership_own', 'home_ownership_rent'
    ],
    'verification_status': [
        'verification_status_not_verified',
        'verification_status_source_verified',
        'verification_status_verified'
    ],
    'purpose': [
        'purpose_car', 'purpose_credit_card', 'purpose_debt_consolidation',
        'purpose_educational', 'purpose_home_improvement', 'purpose_house',
        'purpose_major_purchase', 'purpose_medical', 'purpose_moving', 'purpose_other',
        'purpose_renewable_energy', 'purpose_small_business', 'purpose_vacation',
        'purpose_wedding'
    ],
    'addr_state': [
        'addr_state_ak', 'addr_state_al', 'addr_state_ar', 'addr_state_az', 'addr_state_ca',
        'addr_state_co', 'addr_state_ct', 'addr_state_dc', 'addr_state_de', 'addr_state_fl',
        'addr_state_ga', 'addr_state_hi', 'addr_state_ia', 'addr_state_id', 'addr_state_il',
        'addr_state_in', 'addr_state_ks', 'addr_state_ky', 'addr_state_la', 'addr_state_ma',
        'addr_state_md', 'addr_state_me', 'addr_state_mi', 'addr_state_mn', 'addr_state_mo',
        'addr_state_ms', 'addr_state_mt', 'addr_state_nc', 'addr_state_ne', 'addr_state_nh',
        'addr_state_nj', 'addr_state_nm', 'addr_state_nv', 'addr_state_ny', 'addr_state_oh',
        'addr_state_ok', 'addr_state_or', 'addr_state_pa', 'addr_state_ri', 'addr_state_sc',
        'addr_state_sd', 'addr_state_tn', 'addr_state_tx', 'addr_state_ut', 'addr_state_va',
        'addr_state_vt', 'addr_state_wa', 'addr_state_wi', 'addr_state_wv', 'addr_state_wy'
    ],
    'initial_list_status': ['initial_list_status_f', 'initial_list_status_w']
}



# Configuration for features with high missing values
FEATURES_TO_KEEP_WITH_HIGH_MEANINGFUL_MISSING = {
    'features': [
        'mths_since_last_record',
        'mths_since_last_major_derog',
        'mths_since_last_delinq'
    ],
    'binning': {
        'bins': [0, 12, 36, float('inf')],
        'labels': ['<12 months', '12-36 months', '>36 months'],
        'no_record_label': 'No record',
        'encoding': {
            'No record': 0,
            '<12 months': 1,
            '12-36 months': 2,
            '>36 months': 3
        }
    }
}


# These are patterns of missing features in rows we allow to drop entirely (based on data quality analysis)
REMOVABLE_MISSING_PATTERNS = {
    "train": [
        "emp_title, collections_12_mths_ex_med",
        "emp_title, revol_util",
        "revol_util, collections_12_mths_ex_med",
        "revol_util, collections_12_mths_ex_med, earliest_cr_line_date",
        "emp_title, emp_length, revol_util",
        "emp_title, revol_util, collections_12_mths_ex_med, earliest_cr_line_date"
    ],
    "valid": [
        "emp_title, collections_12_mths_ex_med",
        "emp_title, revol_util",
        "revol_util, collections_12_mths_ex_med",
        "revol_util, collections_12_mths_ex_med, earliest_cr_line_date",
        "emp_title, emp_length, revol_util",
    ],
    "test": [
        "emp_title, revol_util",
        "emp_title, collections_12_mths_ex_med",
        "emp_length, revol_util",
        "emp_title, emp_length, revol_util",
        "revol_util, collections_12_mths_ex_med, earliest_cr_line_date",
        "emp_title, revol_util, collections_12_mths_ex_med, earliest_cr_line_date"
    ]
}


# Predefined US regions mapping
US_REGIONS = {
    'West': ['CA', 'OR', 'WA', 'NV', 'AZ', 'NM', 'CO', 'UT', 'ID', 'MT', 'WY', 'HI', 'AK'],
    'South': ['TX', 'FL', 'GA', 'NC', 'VA', 'TN', 'SC', 'LA', 'AL', 'KY', 'OK', 'AR', 'MS', 'WV', 'DE', 'MD', 'DC'],
    'Midwest': ['IL', 'OH', 'MI', 'IN', 'MO', 'MN', 'WI', 'IA', 'KS', 'NE', 'SD', 'ND'],
    'Northeast': ['NY', 'NJ', 'PA', 'MA', 'CT', 'NH', 'RI', 'VT', 'ME']
}


OUTLIER_FEATURE_GROUPS = {
    "continuous_numeric": [
        "loan_amnt", "installment", "annual_inc", "revol_bal",
        "tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim", "credit_age_months"
    ],
    "discrete_numeric": [
        "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec",
        "total_acc", "collections_12_mths_ex_med",
    ],
    "ordinal_features": [
        "sub_grade", "emp_length"
    ],
    "ratio_percent": [
        "dti", "revol_util", "int_rate", 'int_rate_deviation'
    ],
    "risk_indicators": [
        "risk_score", "financial_stability",
        "debt_pressure", "risk_acceleration"
    ]
}


PARAM_GRID_LOG_REG = {
    'C': [0.01, 0.1, 1, 10],
    'penalty': ['l2'],
    'solver': ['liblinear'],
    'class_weight': [None, 'balanced'],
    'max_iter': [100]

}


PARAM_GRID_SVC = {
    'C': [0.01, 0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto'],
    'class_weight': [None, 'balanced'],
    'probability': [False]
}

PARAM_GRID_RF = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'class_weight': [None, 'balanced']
}

PARAM_GRID_GB = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1],
    'max_depth': [3, 5]
}

PARAM_GRID_LGBM = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1],
    'num_leaves': [31, 50],
    'boosting_type': ['gbdt'],
    'class_weight': [None, 'balanced']
}



MODEL_PATHS = {
    "logistic_regression": "../outputs/models/logistic_regression",
    "random_forest": "../outputs/models/random_forest",
    "xgboost": "../outputs/models/xgboost",
    "lightgbm": "../outputs/models/lightgbm",
}

