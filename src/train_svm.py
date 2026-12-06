import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    accuracy_score,
    RocCurveDisplay
)

X_train = pd.read_csv('data/processed/X_train.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()

dummy_clf = DummyClassifier(strategy='most_frequent', random_state=42)
dummy_clf.fit(X_train, y_train)
y_pred_dummy = dummy_clf.predict(X_test)
y_prob_dummy = dummy_clf.predict_proba(X_test)[:, 1]

default_svm = CalibratedClassifierCV(SVC(random_state=42), cv=3, ensemble=False)
default_svm.fit(X_train, y_train)
y_pred_def = default_svm.predict(X_test)
y_prob_def = default_svm.predict_proba(X_test)[:, 1]

best_base_svm = SVC(kernel='linear', C=0.1, class_weight='balanced', random_state=42)
best_base_svm.fit(X_train, y_train)
y_pred_best = best_base_svm.predict(X_test)

best_svm_prob = CalibratedClassifierCV(
    SVC(kernel='linear', C=0.1, class_weight='balanced', random_state=42),
    cv=5,
    ensemble=False
)
best_svm_prob.fit(X_train, y_train)
y_prob_best = best_svm_prob.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, y_pred_best)
tn, fp, fn, tp = cm.ravel()
print(f"Confusion Matrix Breakdown -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")

models = [
    ("Dummy Baseline", y_pred_dummy, y_prob_dummy),
    ("Default SVC", y_pred_def, y_prob_def),
    ("Tuned Linear SVM (C=0.1)", y_pred_best, y_prob_best),
]

print("\n--- Model Comparison Summary ---")
for name, y_p, y_pr in models:
    print(f"{name:26s} | Acc: {accuracy_score(y_test, y_p):.4f} | "
          f"Prec: {precision_score(y_test, y_p, zero_division=0):.4f} | "
          f"Rec: {recall_score(y_test, y_p):.4f} | "
          f"F1: {f1_score(y_test, y_p):.4f} | "
          f"AUC: {roc_auc_score(y_test, y_pr):.4f}")

os.makedirs('reports/figures', exist_ok=True)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues', cbar=False,
    xticklabels=['Pred: No (0)', 'Pred: Yes (1)'],
    yticklabels=['Actual: No (0)', 'Actual: Yes (1)'],
    annot_kws={'size': 13, 'weight': 'bold'},
    ax=axes[0]
)
axes[0].set_title('A. Confusion Matrix (Tuned Linear SVM, C=0.1)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontsize=11)
axes[0].set_ylabel('True Label', fontsize=11)

RocCurveDisplay.from_predictions(
    y_test, y_prob_dummy, name='Dummy Baseline',
    curve_kwargs={'linestyle': '--', 'color': '#95a5a6'}, ax=axes[1]
)
RocCurveDisplay.from_predictions(
    y_test, y_prob_def, name='Default SVC',
    curve_kwargs={'color': '#3498db'}, ax=axes[1]
)
RocCurveDisplay.from_predictions(
    y_test, y_prob_best, name='Tuned SVM (Linear, C=0.1)',
    curve_kwargs={'color': '#2ecc71', 'linewidth': 2.2}, ax=axes[1]
)
axes[1].set_title('B. ROC Curve Comparison on Test Set', fontsize=12, fontweight='bold')
axes[1].legend(loc='lower right')

plt.tight_layout()
plt.savefig('reports/figures/fig_svm_evaluation.png', dpi=300)
plt.close()

feat_x, feat_y = 'PageValues', 'ExitRates'
X_2d = X_train[[feat_x, feat_y]].values

svm_2d = SVC(kernel='linear', C=0.1, class_weight='balanced', random_state=42)
svm_2d.fit(X_2d, y_train)

fig, ax = plt.subplots(figsize=(8, 6))
DecisionBoundaryDisplay.from_estimator(
    svm_2d,
    X_2d,
    response_method="predict",
    alpha=0.35,
    cmap=plt.cm.RdYlGn,
    xlabel=f'{feat_x} (Log + Robust Scaled)',
    ylabel=f'{feat_y} (Log + Robust Scaled)',
    ax=ax
)

scatter = ax.scatter(
    X_2d[:, 0], X_2d[:, 1],
    c=y_train,
    cmap=plt.cm.RdYlGn,
    s=18,
    alpha=0.75,
    edgecolors='k',
    linewidths=0.3
)

ax.set_title('SVM (Linear Kernel, C=0.1) 2D Decision Boundary', fontsize=12, fontweight='bold')
handles, _ = scatter.legend_elements()
ax.legend(handles, ['No Purchase (0)', 'Purchase (1)'], loc='upper right', title='Actual Revenue')

plt.tight_layout()
plt.savefig('reports/figures/fig_svm_2d_boundary.png', dpi=300)
plt.close()

os.makedirs('models', exist_ok=True)
joblib.dump(best_base_svm, 'models/svm_best_model.pkl')
joblib.dump(best_svm_prob, 'models/svm_best_prob_model.pkl')
print("Successfully saved figures and models!")