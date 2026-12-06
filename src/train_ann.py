import os
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs" / "ann_test"


def load_processed_data():
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze().astype(int)
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze().astype(int)
    return X_train, X_test, y_train, y_test


def find_oof_best_threshold(estimator, X_train, y_train, sample_weights):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(
        clone(estimator),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        params={"sample_weight": sample_weights},
        n_jobs=-1,
    )[:, 1]

    y_arr = y_train.to_numpy()
    best_t, best_f1 = 0.50, -1.0
    for t in np.linspace(0.20, 0.80, 601):
        preds = (oof_probs >= t).astype(int)
        score = f1_score(y_arr, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)

    return round(best_t, 4), float(best_f1), oof_probs


def save_diagnostic_plots(best_ann, y_test, test_probs, test_preds, best_t, auc_val, f1_val):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax1 = axes[0]
    ax1.plot(best_ann.loss_curve_, color="#1E7A5C", lw=2.2, label="Training Log-Loss")
    ax1.set_title("1. ANN Training Loss Convergence", fontweight="bold")
    ax1.set_xlabel("Epochs (Iterations)")
    ax1.set_ylabel("Log-Loss")
    ax1.grid(True, alpha=0.3)

    if hasattr(best_ann, "validation_scores_") and best_ann.validation_scores_:
        ax1_twin = ax1.twinx()
        ax1_twin.plot(
            best_ann.validation_scores_,
            color="#F08A24",
            lw=2.0,
            ls="--",
            label="Val Accuracy (Early Stop)",
        )
        ax1_twin.set_ylabel("Validation Score", color="#F08A24")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_twin.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=9)
    else:
        ax1.legend(loc="upper right", fontsize=9)

    ax2 = axes[1]
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    ax2.plot(fpr, tpr, color="#1E7A5C", lw=2.5, label=f"Tuned ANN (AUC = {auc_val:.4f})")
    ax2.plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=1.2, label="Random Guess (0.50)")
    ax2.set_title("2. Test Set ROC Curve (Target > 0.85)", fontweight="bold")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(loc="lower right", fontsize=9.5)
    ax2.grid(True, alpha=0.3)

    ax3 = axes[2]
    cm = confusion_matrix(y_test, test_preds)
    im = ax3.imshow(cm, cmap="Greens")
    ax3.set_title(f"3. Confusion Matrix (Cutoff = {best_t:.3f}, F1 = {f1_val:.4f})", fontweight="bold")
    ax3.set_xticks([0, 1])
    ax3.set_yticks([0, 1])
    ax3.set_xticklabels(["Pred: No Buy (0)", "Pred: Buy (1)"])
    ax3.set_yticklabels(["Actual: No Buy (0)", "Actual: Buy (1)"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "#16302A"
            ax3.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13, fontweight="bold", color=color)

    plt.tight_layout()
    plot_path = OUTPUT_DIR / "ann_evaluation_summary.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def main():
    print("=" * 68)
    print("  ANN (Multi-Layer Perceptron) Standalone Training & Evaluation")
    print("=" * 68)

    X_train, X_test, y_train, y_test = load_processed_data()
    print(f"[1/5] Loaded dataset -> Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"      Positive class rate -> Train: {y_train.mean()*100:.2f}%, Test: {y_test.mean()*100:.2f}%\n")

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    base_mlp = MLPClassifier(
        activation="relu",
        solver="adam",
        batch_size=64,
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=42,
    )

    param_grid = {
        "hidden_layer_sizes": [(64, 32), (128, 64), (64,)],
        "alpha": [0.01, 0.05, 0.10],
    }

    print("[2/5] Running 5-Fold Stratified GridSearchCV (scoring='roc_auc')...")
    t0 = time.time()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=base_mlp,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_train, y_train, sample_weight=sample_weights)
    elapsed = time.time() - t0

    best_ann = grid.best_estimator_
    print(f"      Done in {elapsed:.1f}s | Best Params: {grid.best_params_}")
    print(f"      Best 5-Fold CV ROC-AUC: {grid.best_score_:.4f} (Stopped at epoch {best_ann.n_iter_})\n")

    print("[3/5] Calibrating decision threshold via 5-Fold OOF F1 optimization...")
    best_t, oof_f1, _ = find_oof_best_threshold(best_ann, X_train, y_train, sample_weights)
    print(f"      Optimal OOF Threshold: {best_t:.4f} (Train OOF F1 = {oof_f1:.4f})\n")

    print("[4/5] Evaluating on Unseen Hold-out Test Set (N = 2,441)...")
    test_probs = best_ann.predict_proba(X_test)[:, 1]
    preds_default = (test_probs >= 0.50).astype(int)
    preds_tuned = (test_probs >= best_t).astype(int)

    acc = accuracy_score(y_test, preds_tuned)
    prec = precision_score(y_test, preds_tuned, zero_division=0)
    rec = recall_score(y_test, preds_tuned, zero_division=0)
    f1_def = f1_score(y_test, preds_default, zero_division=0)
    f1_opt = f1_score(y_test, preds_tuned, zero_division=0)
    roc_auc = roc_auc_score(y_test, test_probs)
    brier = brier_score_loss(y_test, test_probs)
    tn, fp, fn, tp = confusion_matrix(y_test, preds_tuned).ravel()

    print("-" * 68)
    print(f"  Test Accuracy          : {acc:.4f}")
    print(f"  Test Precision         : {prec:.4f}")
    print(f"  Test Recall            : {rec:.4f}")
    print(f"  Test F1 (0.50 cutoff)  : {f1_def:.4f}")
    print(f"  Test F1 (OOF {best_t:.3f})    : {f1_opt:.4f}   [Target > 0.65 -> {'PASS' if f1_opt > 0.65 else 'FAIL'}]")
    print(f"  Test ROC-AUC           : {roc_auc:.4f}   [Target > 0.85 -> {'PASS' if roc_auc > 0.85 else 'FAIL'}]")
    print(f"  Test Brier Score       : {brier:.4f}   (Lower is better)")
    print(f"  Confusion Matrix       : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("-" * 68)
    print("\nDetailed Classification Report (OOF Tuned Threshold):")
    print(classification_report(y_test, preds_tuned, target_names=["No Purchase (0)", "Purchase (1)"], digits=4))

    # 保存模型与诊断图
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = MODELS_DIR / "ann_best_model.pkl"
    joblib.dump(
        {
            "model": best_ann,
            "best_params": grid.best_params_,
            "oof_threshold": best_t,
            "test_metrics": {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1_opt,
                "roc_auc": roc_auc,
                "brier": brier,
                "cm": [int(tn), int(fp), int(fn), int(tp)],
            },
        },
        model_path,
    )
    plot_path = save_diagnostic_plots(best_ann, y_test, test_probs, preds_tuned, best_t, roc_auc, f1_opt)

    print(f"[5/5] Saved model artifact -> {model_path}")
    print(f"      Saved diagnostic plot -> {plot_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()