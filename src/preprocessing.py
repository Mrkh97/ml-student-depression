import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def clean_sleep_duration(s):
    """Extract numeric hours from sleep duration string."""
    match = re.search(r"(\d+(\.\d+)?)", str(s))
    return float(match.group(1)) if match else np.nan

def preprocess_data(data):
    """
    Clean, feature engineer, encode, and scale the data.
    Returns: X_train, X_test, y_train, y_test
    """
    df = data.copy()

    # 1. Target conversion
    if 'Depression' in df.columns:
        df['Depression'] = df['Depression'].astype(int)

    # 2. Clean Sleep Duration
    df['Sleep Duration'] = df['Sleep Duration'].apply(clean_sleep_duration)
    # Fill missing with median
    df['Sleep Duration'].fillna(df['Sleep Duration'].median(), inplace=True)

    # 3. Feature Engineering
    df['Total Pressure'] = df['Academic Pressure'] + df['Work Pressure']

    # 4. Categorical Definitions
    # Explicitly list all categorical columns found in previous analysis
    cat_features = [
        'Gender', 'City', 'Profession', 'Degree', 'Dietary Habits',
        'Have you ever had suicidal thoughts ?', 'Family History of Mental Illness', 'Financial Stress'
    ]

    # Ensure they are strings to avoid mixed type issues
    for col in cat_features:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # 5. One-Hot Encoding
    # Start with get_dummies
    df_encoded = pd.get_dummies(df, columns=[c for c in cat_features if c in df.columns], drop_first=True)

    # 6. Separate X and y
    drop_cols = ['id', 'Depression']
    # Filter validation in case 'id' isn't there
    actual_drop_cols = [c for c in drop_cols if c in df_encoded.columns]

    X = df_encoded.drop(columns=actual_drop_cols)
    y = df['Depression']

    # 7. Scaling
    # Identify numerical columns for scaling
    num_feats = ['Age', 'Academic Pressure', 'Work Pressure', 'CGPA',
                 'Study Satisfaction', 'Job Satisfaction', 'Sleep Duration',
                 'Work/Study Hours', 'Total Pressure']

    # Only scale columns that exist
    existing_num_feats = [c for c in num_feats if c in X.columns]

    scaler = StandardScaler()
    X[existing_num_feats] = scaler.fit_transform(X[existing_num_feats])

    print(f"Preprocessing complete. Feature matrix shape: {X.shape}")

    # 8. Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test

