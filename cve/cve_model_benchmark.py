import os
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, fbeta_score


# --- 1. Custom Text Cleaner ---
class TextCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        cleaned_texts = []
        for text in X:
            if not isinstance(text, str):
                text = str(text)
            text = text.lower()
            text = re.sub(r'[^a-z0-9\s]', '', text)
            text = re.sub(r'\s+', ' ', text).strip()
            cleaned_texts.append(text)
        return cleaned_texts


# --- 2. Dense Transformer ---
class DenseTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Convert sparse matrix to dense array for HistGradientBoosting
        if hasattr(X, "toarray"):
            return X.toarray()
        return X


# --- 3. Benchmarking Function ---
def run_benchmark():
    print("=== CVE Model Benchmarking: Task 2 ===\n")

    INPUT_FILE = os.path.join('data', 'cve_ml_ready.csv')
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    # Load Data
    df = pd.read_csv(INPUT_FILE)

    # Force conversion to standard NumPy arrays to fix PyArrow compatibility
    X = df['DESCRIPTION'].to_numpy()
    y = df['is_critical'].to_numpy()

    # Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"1. Data Split Complete.")
    print(f"   Train size: {len(X_train)}, Test size: {len(X_test)}")
    print(f"   Train Critical Ratio: {sum(y_train) / len(y_train):.2%}\n")

    # Define the 3 Candidate Models
    models = {
        'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42),
        'HistGradientBoosting': HistGradientBoostingClassifier(class_weight='balanced', random_state=42)
    }

    print("2. Training and Evaluating Models...\n")
    print(f"{'Model':<25} | {'PR-AUC':<10} | {'F2-Score':<10} | {'Recall':<10}")
    print("-" * 65)

    best_model_name = None
    best_prauc = 0.0

    # Loop through models
    for name, model in models.items():

        # Direct Pipeline (Simpler and more robust for text-only benchmarking)
        full_pipeline = Pipeline([
            ('cleaner', TextCleaner()),
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')),
            ('to_dense', DenseTransformer()),
            ('classifier', model)
        ])

        # Train the model
        full_pipeline.fit(X_train, y_train)

        # Get predictions
        y_pred_proba = full_pipeline.predict_proba(X_test)[:, 1]
        y_pred = full_pipeline.predict(X_test)

        # Calculate Metrics
        pr_auc = average_precision_score(y_test, y_pred_proba)
        f2 = fbeta_score(y_test, y_pred, beta=2)
        recall = fbeta_score(y_test, y_pred, beta=1)

        print(f"{name:<25} | {pr_auc:<10.4f} | {f2:<10.4f} | {recall:<10.4f}")

        # Track the best model
        if pr_auc > best_prauc:
            best_prauc = pr_auc
            best_model_name = name

    print("-" * 65)
    print(f"\n=== WINNER ===")
    print(f"Best Model: {best_model_name} (PR-AUC: {best_prauc:.4f})")
    print("Benchmark complete. Ready for Task 3 (Serialization).")


if __name__ == "__main__":
    run_benchmark()