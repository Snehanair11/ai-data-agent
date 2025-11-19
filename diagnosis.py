# diagnosis.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def load_csv(uploaded_file):
    """Safely read CSV using multiple fallbacks."""
    try:
        return pd.read_csv(uploaded_file)
    except Exception:
        uploaded_file.seek(0)
        try:
            return pd.read_csv(uploaded_file, encoding="latin1")
        except Exception:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, sep=None, engine="python")


def calculate_diagnostics(df):
    """Returns diagnostics: nulls, duplicates, outliers per column."""
    diagnostics = {}

    diagnostics['num_rows'] = df.shape[0]
    diagnostics['num_columns'] = df.shape[1]
    diagnostics['columns'] = list(df.columns)
    diagnostics['missing_values'] = df.isnull().sum().to_dict()
    diagnostics['duplicate_rows'] = df.duplicated().sum()

    # Detect outliers using Z-score for numeric columns
    outliers = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if df[col].std(ddof=0) == 0 or df[col].isnull().all():
            outliers[col] = 0
            continue

        z_scores = (df[col] - df[col].mean()) / df[col].std(ddof=0)
        outliers[col] = int((np.abs(z_scores) > 3).sum())

    diagnostics['outliers'] = outliers

    return diagnostics


def clean_dataset(df):
    """
    Custom cleaning (AutoClean replacement):
    - Removes duplicates
    - Fills missing values
    - Removes outliers using Z-score
    - Label encodes categoricals
    - Scales numeric columns
    """

    # 1. Remove duplicates
    df = df.drop_duplicates()

    # 2. Fill missing values
    for col in df.columns:
        if df[col].dtype == "object":
            # Categorical → mode
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown")
        else:
            # Numeric → mean
            df[col] = df[col].fillna(df[col].mean())

    # 3. Remove outliers (Z-score > 3)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].std(ddof=0) > 0:
            z_scores = (df[col] - df[col].mean()) / df[col].std(ddof=0)
            df = df[np.abs(z_scores) <= 3]

    # 4. Encode categorical values
    label_encoder = LabelEncoder()
    for col in df.select_dtypes(include=["object"]).columns:
        try:
            df[col] = label_encoder.fit_transform(df[col].astype(str))
        except:
            pass

    # 5. Scale numeric columns
    scaler = MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df.reset_index(drop=True)
