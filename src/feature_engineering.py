import pandas as pd


def add_issue_date_parts(df):
    """
    Add year, month, and quarter features extracted from issue_d_date.

    Parameters:
    df (pd.DataFrame): DataFrame containing the 'issue_d_date' column (as datetime)

    Returns:
    pd.DataFrame: DataFrame with added 'issue_year', 'issue_month', and 'issue_quarter' columns
    """
    df['issue_year'] = df['issue_d_date'].dt.year
    df['issue_month'] = df['issue_d_date'].dt.month
    df['issue_quarter'] = df['issue_d_date'].dt.quarter
    return df

def compute_credit_age(df: pd.DataFrame, issue_col: str = 'issue_d_date', credit_col: str = 'earliest_cr_line_date') -> pd.DataFrame:
    """
    Compute the credit age in months based on issue date and earliest credit line date.

    Parameters:
    ----------
    df : pd.DataFrame
        The input dataframe to process.
    issue_col : str
        Column name representing the loan issue date (should be datetime).
    credit_col : str
        Column name representing the earliest credit line date (should be datetime).

    Returns:
    -------
    pd.DataFrame
        The dataframe with a new column 'credit_age_months' representing the credit age in months.

    Notes:
    -----
    - Both input columns must be datetime format. If not, convert them before calling this function.
    - This transformation avoids data leakage as it only uses historical information.
    """
    df = df.copy()
    df['credit_age_months'] = (df[issue_col].dt.to_period('M') - df[credit_col].dt.to_period('M')).apply(lambda x: x.n)
    return df


def add_crisis_period_flag(df):
    """
    Add a binary feature indicating if the loan was issued during the 2007-2009 crisis period.

    Parameters:
    df (pd.DataFrame): DataFrame with 'issue_d_date' column (datetime)

    Returns:
    pd.DataFrame: DataFrame with new 'crisis_period' column (0 or 1)
    """
    df['crisis_period'] = ((df['issue_d_date'] >= '2007-01-01') & (df['issue_d_date'] <= '2009-12-31')).astype(int)
    return df

def add_int_rate_deviation(df):
    """
    Add a feature showing deviation of 'int_rate' from its 6-month rolling average by issue month-year.

    Parameters:
    df (pd.DataFrame): DataFrame with 'issue_d_date' (datetime) and 'int_rate' columns

    Returns:
    pd.DataFrame: DataFrame with new 'int_rate_deviation' column
    """
    df['issue_month_year'] = df['issue_d_date'].dt.strftime('%Y-%m')
    rolling_avg = df.groupby('issue_month_year')['int_rate'].mean().rolling(6).mean()
    df['int_rate_deviation'] = df['int_rate'] - df['issue_month_year'].map(rolling_avg)
    return df


def add_int_rate_deviation(df_train, df_valid, df_test):
    """
    Calculate the 6-month rolling average of 'int_rate' grouped by issue month-year from 'issue_d_date',
    and create a new feature 'int_rate_deviation' as difference between 'int_rate' and this rolling average.
    Uses only training data for rolling average calculation to avoid leakage,
    then maps it to validation and test sets.

    Parameters:
    -----------
    df_train, df_valid, df_test : pd.DataFrame
        DataFrames with 'int_rate' and 'issue_d_date' columns.

    Returns:
    --------
    df_train, df_valid, df_test : pd.DataFrame
        DataFrames with new 'int_rate_deviation' feature.
    """
    # Extract issue month-year as string '%Y-%m'
    train_month_year = df_train['issue_d_date'].dt.strftime('%Y-%m')

    # Compute monthly mean int_rate on train set
    monthly_mean = df_train.groupby(train_month_year)['int_rate'].mean()

    # Calculate 6-month rolling average (on monthly mean)
    rolling_avg = monthly_mean.rolling(window=6, min_periods=1).mean()

    # Map rolling_avg to train, valid, test using their own 'issue_d_date'
    def map_deviation(df):
        issue_month_year = df['issue_d_date'].dt.strftime('%Y-%m')
        deviation = df['int_rate'] - issue_month_year.map(rolling_avg)
        return deviation

    df_train['int_rate_deviation'] = map_deviation(df_train)
    df_valid['int_rate_deviation'] = map_deviation(df_valid)
    df_test['int_rate_deviation'] = map_deviation(df_test)

    return df_train, df_valid, df_test


def add_risk_acceleration(df_train, df_valid, df_test):
    """
    Adds a feature measuring the month-over-month change in average sub_grade
    as a proxy for portfolio risk acceleration. Computed only using training data.
    NaNs from diff() or missing months are imputed.
    """
    # Make copies to avoid SettingWithCopyWarning if original DFs are views
    # Ensure these are deep copies if the original DFs are modified later outside this function
    df_train_copy = df_train.copy()
    df_valid_copy = df_valid.copy()
    df_test_copy = df_test.copy()

    # Generate issue_month_year just for computation for training data
    train_temp = df_train_copy.copy()  # Make a copy for temp operations
    train_temp['issue_month_year'] = train_temp['issue_d_date'].dt.to_period("M").astype(str)

    # Compute average sub_grade per month (assumes sub_grade already encoded as numeric)
    # Sort by month to ensure correct diff calculation
    monthly_avg_sub_grade = train_temp.groupby('issue_month_year')['sub_grade'].mean().sort_index()
    risk_trend = monthly_avg_sub_grade.diff()

    # Get the median of the calculated risk_trend to impute NaNs
    # This median will be calculated ONLY from the non-NaN values of risk_trend from training data.
    imputation_value = risk_trend.median()
    # If the trend itself is all NaNs (e.g., only one month in train_temp), default to 0
    if pd.isna(imputation_value):
        imputation_value = 0

        # Apply to all sets and impute NaNs
    for df in [df_train_copy, df_valid_copy, df_test_copy]:
        temp_issue_month_year = df['issue_d_date'].dt.to_period("M").astype(str)
        df['risk_acceleration'] = temp_issue_month_year.map(risk_trend)

        # Impute any NaNs in 'risk_acceleration' in current dataframe
        # NaNs can arise from diff() (first month) or months not present in training data
        # --- CHANGE THIS LINE TO AVOID THE FUTUREWARNING ---
        df['risk_acceleration'] = df['risk_acceleration'].fillna(imputation_value)
        # Instead of inplace=True, assign the result back to the column.

    return df_train_copy, df_valid_copy, df_test_copy

def calculate_risk_score(df):
    """
    Calculate a continuous risk score and a binary extreme high risk flag for each record in the DataFrame.

    Parameters:
    df (pd.DataFrame): Input DataFrame with required columns:
        - 'sub_grade' (numeric)
        - 'term_int' (integer)
        - 'dti' (numeric)
        - 'revol_util' (numeric)
        - 'delinq_2yrs' (integer)
        - 'emp_length' (numeric)

    Returns:
    pd.DataFrame: The same DataFrame with two new columns:
        - 'extreme_high_risk': binary flag (1 if sub_grade > 20 and term_int == 60, else 0)
        - 'risk_score': continuous risk score computed by weighted sum of features
    """
    df['high_risk'] = (
            (df['sub_grade'] > 20) &
            (df['term_int'] == 60)
    ).astype(int)

    df['risk_score'] = (
            0.30 * df['sub_grade'] +
            0.25 * (df['dti'] / 10) +
            0.20 * (df['term_int'] == 60) * 2 +
            0.15 * df['revol_util'] / 10 +
            0.10 * df['delinq_2yrs']
    )

    return df


def add_financial_features(df):
    """
    Add new financial-related features to the DataFrame.

    Parameters:
    df (pd.DataFrame): Input DataFrame with columns:
        - 'annual_inc' (annual income)
        - 'loan_amnt' (loan amount)
        - 'revol_util' (revolving utilization %)
        - 'dti' (debt-to-income ratio)
        - 'delinq_2yrs' (number of delinquencies in last 2 years)
        - 'credit_age_months' (age of credit in months)
        - 'installment' (monthly installment)

    Returns:
    pd.DataFrame: The same DataFrame with three new columns:
        - 'financial_stability': composite score of income, loan amount, revol_util, and dti
        - 'recent_delinq_ratio': ratio of recent delinquencies to credit age (risk over time)
        - 'debt_pressure': measure of monthly debt pressure relative to income
    """

    # Composite indicator of financial stability: higher is better
    df['financial_stability'] = (
        (df['annual_inc'] / df['loan_amnt']) *
        (1 - df['revol_util'] / 100) -
        df['dti']
    )

    # Ratio of recent delinquencies adjusted by credit age (avoid division by zero with +1)
    df['recent_delinq_ratio'] = (
        df['delinq_2yrs'] / (df['credit_age_months'] + 1)
    )

    # Monthly debt pressure: installment as fraction of monthly net income after installment
    df['debt_pressure'] = (
        df['installment'] / (df['annual_inc'] / 12 - df['installment'] + 1e-9)  # add tiny value to avoid zero division
    )

    return df





