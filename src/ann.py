import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, TunedThresholdClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

# 1. Load preprocessed datasets (already scaled & encoded strictly on train split)
X_train = pd.read_csv('data/processed/X_train.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()

print(f"Loaded X_train: {X_train.shape} | X_test: {X_test.shape}")
print(f"Train positive rate: {y_train.mean():.4f} | Test positive rate: {y_test.mean():.4f}")

# 2. Baseline Models (Dummy Majority & Untuned Default ANN)
dummy_clf = DummyClassifier(strategy='most_frequent', random_state=42)
dummy_clf.fit(X_train, y_train)
y_pred_dummy = dummy_clf.predict(X_test)
y_prob_dummy = dummy_clf.predict_proba(X_test)[:, 1]

default_ann = MLPClassifier(max_iter=500, random_state=42)
default_ann.fit(X_train, y_train)
y_pred_def = default_ann.predict(X_test)
y_prob_def = default_ann.predict_proba(X_test)[:, 1]

# 3. Hyperparameter Tuning via 5-Fold Stratified CV on Training Set Only
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

base_mlp = MLPClassifier(
    solver='adam',
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=15,
    random_state=42
)

param_grid = {
    'hidden_layer_sizes': [(64,), (64, 32), (128, 64)],
    'activation': ['relu', 'tanh'],
    'alpha': [0.001, 0.01, 0.1],
    'learning_rate_init': [0.001, 0.005]
}

grid_search = GridSearchCV(
    estimator=base_mlp,
    param_grid=param_grid,
    scoring='roc_auc',
    cv=cv_strategy,
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train, y_train)

best_mlp = grid_search.best_estimator_
print("\n=== BEST ANN HYPERPARAMETERS (5-FOLD CV) ===")
print("Best Params:", grid_search.best_params_)
print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")

# 4. Optimize Decision Threshold for Imbalanced Target (F1 Maximization via Out-of-Fold CV)
# Wraps best_mlp so .predict() uses the optimal F1 threshold while .predict_proba() outputs calibrated probabilities
tuned_ann = TunedThresholdClassifierCV(
    estimator=best_mlp,
    scoring='f1',
    cv=cv_strategy,
    n_jobs=-1,
    random_state=42
)
tuned_ann.fit(X_train, y_train)
print(f"Optimal Decision Threshold (CV F1-maximized): {tuned_ann.best_threshold_:.4f}")

# 5. Final Evaluation on Unseen Test Set
y_pred_best = tuned_ann.predict(X_test)
y_prob_best = tuned_ann.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, y_pred_best)
tn, fp, fn, tp = cm.ravel()
print(f"\nConfusion Matrix Breakdown (Tuned ANN) -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")

models = [
    ("Dummy Baseline", y_pred_dummy, y_prob_dummy),
    ("Default MLP (Untuned)", y_pred_def, y_prob_def),
    ("Tuned ANN (Threshold-Opt)", y_pred_best, y_prob_best),
]

print("\n--- Model Comparison Summary (Unseen Test Set) ---")
for name, y_p, y_pr in models:
    print(f"{name:26s} | Acc: {accuracy_score(y_test, y_p):.4f} | "
          f"Prec: {precision_score(y_test, y_p, zero_division=0):.4f} | "
          f"Rec: {recall_score(y_test, y_p):.4f} | "
          f"F1: {f1_score(y_test, y_p):.4f} | "
          f"AUC: {roc_auc_score(y_test, y_pr):.4f} | "
          f"Brier: {brier_score_loss(y_test, y_pr):.4f}")

# 6. Visualization 1: Confusion Matrix & ROC Curve Comparison
os.makedirs('reports/figures', exist_ok=True)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

sns.heatmap(
    cm, annot=True, fmt='d', cmap='Greens', cbar=False,
    xticklabels=['Pred: No (0)', 'Pred: Yes (1)'],
    yticklabels=['Actual: No (0)', 'Actual: Yes (1)'],
    annot_kws={'size': 13, 'weight': 'bold'},
    ax=axes[0]
)
axes[0].set_title(f'A. Confusion Matrix (Tuned ANN, Thresh={tuned_ann.best_threshold_:.2f})', fontsize=11.5, fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontsize=11)
axes[0].set_ylabel('True Label', fontsize=11)

RocCurveDisplay.from_predictions(
    y_test, y_prob_dummy, name='Dummy Baseline',
    curve_kwargs={'linestyle': '--', 'color': '#95a5a6'}, ax=axes[1]
)
RocCurveDisplay.from_predictions(
    y_test, y_prob_def, name='Default MLP (Untuned)',
    curve_kwargs={'color': '#3498db'}, ax=axes[1]
)
RocCurveDisplay.from_predictions(
    y_test, y_prob_best, name='Tuned ANN (Threshold-Opt)',
    curve_kwargs={'color': '#2ecc71', 'linewidth': 2.2}, ax=axes[1]
)
axes[1].set_title('B. ROC Curve Comparison on Test Set', fontsize=11.5, fontweight='bold')
axes[1].legend(loc='lower right')

plt.tight_layout()
plt.savefig('reports/figures/fig_ann_evaluation.png', dpi=300)
plt.close()

# 7. Visualization 2: Training Loss Curve & Precision-Recall Trade-off
fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

# Plot A: Loss curve of the fitted best_mlp inside tuned_ann
fitted_mlp = tuned_ann.estimator_
axes[0].plot(fitted_mlp.loss_curve_, color='#2c3e50', linewidth=2, label='Training Log-Loss')
if hasattr(fitted_mlp, 'validation_scores_') and fitted_mlp.validation_scores_ is not None:
    ax_val = axes[0].twinx()
    ax_val.plot(fitted_mlp.validation_scores_, color='#e67e22', linestyle='--', linewidth=1.8, label='Internal Val Score')
    ax_val.set_ylabel('Validation Score', color='#e67e22', fontsize=10.5)
axes[0].set_title('A. ANN Convergence & Early Stopping Curve', fontsize=11.5, fontweight='bold')
axes[0].set_xlabel('Epochs', fontsize=11)
axes[0].set_ylabel('Cross-Entropy Loss', fontsize=11)
axes[0].legend(loc='upper right')

# Plot B: Precision-Recall Curve highlighting the chosen threshold operating point
PrecisionRecallDisplay.from_predictions(
    y_test, y_prob_best, name='Tuned ANN', color='#2ecc71', linewidth=2.2, ax=axes[1]
)
opt_prec = precision_score(y_test, y_pred_best)
opt_rec = recall_score(y_test, y_pred_best)
axes[1].scatter([opt_rec], [opt_prec], color='#e74c3c', s=90, zorder=5,
                label=f'Optimal Operating Point (Thresh={tuned_ann.best_threshold_:.2f})')
axes[1].set_title('B. Precision-Recall Trade-Off (Imbalanced Target)', fontsize=11.5, fontweight='bold')
axes[1].legend(loc='lower left')

plt.tight_layout()
plt.savefig('reports/figures/fig_ann_diagnostics.png', dpi=300)
plt.close()

# 8. Export Model for Streamlit App (matches app/compare.py registry path!)
os.makedirs('models', exist_ok=True)
joblib.dump(tuned_ann, 'models/ann_model.pkl')
print("\nSuccessfully saved figures and 'models/ann_model.pkl'!")