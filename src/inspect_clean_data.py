import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

X_train = pd.read_csv('data/processed/X_train.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv').squeeze()
y_test = pd.read_csv('data/processed/y_test.csv').squeeze()

print("=== POST-PROCESSING VERIFICATION (FROM SAVED CSVs) ===")
print(f"Loaded shapes -> X_train: {X_train.shape}, y_train: {y_train.shape} | X_test: {X_test.shape}, y_test: {y_test.shape}")

train_inf = np.isinf(X_train.to_numpy()).sum()
test_inf = np.isinf(X_test.to_numpy()).sum()
print(f"NaN / Inf check     -> Train NaN: {X_train.isna().sum().sum()}, Inf: {train_inf} | Test NaN: {X_test.isna().sum().sum()}, Inf: {test_inf}")

non_num = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
col_aligned = list(X_train.columns) == list(X_test.columns)
print(f"Non-numeric cols    -> {len(non_num)} | Train-Test column alignment: {col_aligned}")

zero_var = [c for c in X_train.columns if X_train[c].nunique() <= 1]
print(f"Zero-variance cols  -> {len(zero_var)} {zero_var}")

clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)
auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
print(f"Smoke Test ROC-AUC  -> {auc:.4f} (Target > 0.85)")