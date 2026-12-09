import os
import re
import sys
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, fbeta_score, average_precision_score


# --- 1. Custom Classes (REQUIRED for joblib) ---
class TextCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        cleaned_texts = []
        for text in X:
            if not isinstance(text, str): text = str(text)
            text = text.lower()
            text = re.sub(r'[^a-z0-9\s]', '', text)
            text = re.sub(r'\s+', ' ', text).strip()
            cleaned_texts.append(text)
        return cleaned_texts


class DenseTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self

    def transform(self, X):
        if hasattr(X, "toarray"): return X.toarray()
        return X


# Fix pickle loading issue
sys.modules['__main__'].TextCleaner = TextCleaner
sys.modules['__main__'].DenseTransformer = DenseTransformer


def calculate():
    print("=== Calculating Exact Metrics for cve_model_final.pkl ===\n")

    # Load Data
    df = pd.read_csv(os.path.join('data', 'cve_ml_ready.csv'))
    X = df['DESCRIPTION'].to_numpy()
    y = df['is_critical'].to_numpy()

    # Split exactly how you likely trained it
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Load your actual model
    model = joblib.load(os.path.join('models', 'cve_model_final.pkl'))

    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate Metrics
    pr_auc = average_precision_score(y_test, y_prob)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f2 = fbeta_score(y_test, y_pred, beta=2)  # F2 prioritizes Recall, which is standard for security

    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F2-Score:  {f2:.4f}")

    print("\nCopy these exact numbers into your cve/ui.py file!")


if __name__ == "__main__":
    calculate()