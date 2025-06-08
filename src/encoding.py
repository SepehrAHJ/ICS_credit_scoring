from sklearn.preprocessing import OneHotEncoder
import pandas as pd

def encode_sub_grade(df_train, df_test):
    """
    Encodes the 'sub_grade' column from categorical (e.g., 'A1', 'B3') to numerical (1 to 35).
    """
    grade_mapping = {f'{grade}{num}': (ord(grade) - 65) * 5 + num
                     for grade in 'ABCDEFG'
                     for num in range(1, 6)}

    df_train['sub_grade'] = df_train['sub_grade'].map(grade_mapping)
    df_test['sub_grade'] = df_test['sub_grade'].map(grade_mapping)

    return df_train, df_test


def encode_categorical_column(df, column, encoder=None, fit=False, rare_categories=None, rare_threshold=100):
    """
    Encode a categorical column with RARE handling.

    Parameters:
    - fit: if True, fit encoder & find rare categories
    - if False, must provide encoder & rare_categories

    Returns:
    - df: transformed DataFrame
    - encoder: fitted encoder
    - rare_categories: list of rare values
    """
    tag = "[train]" if fit else "[test]"
    print(f"{tag} 🛠 Processing '{column}'...")

    if fit:
        # Determine rare categories from train
        value_counts = df[column].value_counts()
        rare_categories = value_counts[value_counts < rare_threshold].index.tolist()
        print(f"{tag}  📌 Rare categories: {rare_categories}")

    # Count how many get mapped to RARE
    mapped_to_rare = df[column].isin(rare_categories).sum()
    if not fit:
        print(f"{tag}  ⚠️ {mapped_to_rare} samples with rare categories mapped to 'RARE'")

    # Replace rare categories with 'RARE'
    df[column] = df[column].apply(lambda x: 'RARE' if x in rare_categories else x)

    if fit:
        print(f"{tag}  - Fitting OneHotEncoder...")
        encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
        encoded = encoder.fit_transform(df[[column]])
    else:
        encoded = encoder.transform(df[[column]])

    # Prepare new encoded DataFrame
    categories = [f"{column}_{cat}" for cat in encoder.categories_[0][1:]]
    encoded_df = pd.DataFrame(encoded, columns=categories, index=df.index)

    # Replace original column
    df = pd.concat([df, encoded_df], axis=1)
    df.drop(column, axis=1, inplace=True)

    print(f"{tag}  ✅ Added columns: {categories}")
    return df, encoder, rare_categories




