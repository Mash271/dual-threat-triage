import os
import re
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin


# --- 1. Custom Text Cleaner ---
class TextCleaner(BaseEstimator, TransformerMixin):
    """Custom Scikit-learn transformer to clean raw CVE text."""

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self  # Nothing to learn from the training data for cleaning

    def transform(self, X):
        cleaned_texts = []
        for text in X:
            if not isinstance(text, str):
                text = str(text)  # Handle NaN or non-string values safely

            # Lowercase
            text = text.lower()
            # Remove special characters (keep only letters, numbers, and spaces)
            text = re.sub(r'[^a-z0-9\s]', '', text)
            # Remove extra whitespace
            text = re.sub(r'\s+', ' ', text).strip()

            cleaned_texts.append(text)
        return cleaned_texts


# --- 2. Pipeline Architecture ---
def build_pipeline():
    print("=== CVE ML Pipeline: Text Preprocessing & Vectorization ===\n")

    # Define paths (Assuming we run this from inside the 'cve/' directory)
    INPUT_FILE = os.path.join('data', 'cve_ml_ready.csv')

    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found. Please ensure you are in the 'cve' directory.")
        return

    # Load the Week 1 ML-ready dataset
    df = pd.read_csv(INPUT_FILE)
    print(f"1. Loaded dataset. Shape: {df.shape}")

    # --- CRITICAL: Data Leakage Prevention ---
    feature_cols = ['DESCRIPTION']
    target_col = 'is_critical'

    X = df[feature_cols]
    y = df[target_col]

    # Identify and print dropped columns to prove no leakage
    dropped_cols = [col for col in df.columns if col not in feature_cols and col != target_col]
    print(f"2. Features used: {feature_cols}")
    print(f"3. Target variable: '{target_col}'")
    print(f"4. Dropped columns to prevent leakage: {dropped_cols}\n")

    # --- 3. Define the Text Processing Pipeline ---
    text_pipeline = Pipeline([
        ('cleaner', TextCleaner()),
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words='english'
        ))
    ])

    # --- 4. Combine into ColumnTransformer ---
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', text_pipeline, 'DESCRIPTION')
        ]
    )

    # --- 5. Test the Pipeline ---
    print("5. Fitting and transforming data (this may take a few seconds)...")
    X_processed = preprocessor.fit_transform(X)

    print(f"\n=== SUCCESS ===")
    print(f"Processed feature matrix shape: {X_processed.shape}")
    print(f"Total unique text features (vocabulary size): {X_processed.shape[1]}")
    print("Pipeline is ready for model training.")


if __name__ == "__main__":
    build_pipeline()
