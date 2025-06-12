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
    """
    # Generate issue_month_year just for computation
    train_temp = df_train.copy()
    train_temp['issue_month_year'] = train_temp['issue_d_date'].dt.to_period("M").astype(str)

    # Compute average sub_grade per month (assumes sub_grade already encoded as numeric)
    risk_trend = train_temp.groupby('issue_month_year')['sub_grade'].mean().diff()

    # Apply to all sets
    for df in [df_train, df_valid, df_test]:
        temp_issue = df['issue_d_date'].dt.to_period("M").astype(str)
        df['risk_acceleration'] = temp_issue.map(risk_trend)

    return df_train, df_valid, df_test



