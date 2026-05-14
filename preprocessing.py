"""
Module 1: Data Input & Processing
- Loads the Mall_Customers.xlsx dataset
- Handles missing values
- Encodes categorical features
- Scales numerical features
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_data(filepath: str) -> pd.DataFrame:
    """Load the Excel dataset and return raw DataFrame."""
    df = pd.read_excel(filepath)
    df.columns = df.columns.str.strip()  # strip whitespace from column names
    return df


def preprocess_data(df: pd.DataFrame):
    """
    Preprocess data:
    - Drop ID column
    - Encode categorical columns (Gender, Education, Marital Status)
    - Handle missing values
    - Return processed df + scaler for later use
    """
    processed = df.copy()

    # Drop CustomerID – not a feature
    processed.drop(columns=["CustomerID"], inplace=True, errors="ignore")

    # Fill any missing values with mode (categorical) or median (numerical)
    for col in processed.columns:
        is_string = not pd.api.types.is_numeric_dtype(processed[col])
        if is_string:
            processed[col] = processed[col].fillna(processed[col].mode()[0])
        else:
            processed[col] = processed[col].fillna(processed[col].median())

    # Encode categorical columns
    label_encoders = {}
    cat_cols = processed.select_dtypes(include="object").columns.tolist()
    for col in cat_cols:
        le = LabelEncoder()
        processed[col] = le.fit_transform(processed[col])
        label_encoders[col] = le

    return processed, label_encoders


def scale_features(df: pd.DataFrame, feature_cols: list):
    """Scale selected features using StandardScaler. Returns scaled array + scaler."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[feature_cols])
    return scaled, scaler


def get_feature_options():
    """Return the standard feature columns available for clustering."""
    return ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
