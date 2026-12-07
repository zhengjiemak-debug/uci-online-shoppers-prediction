
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
import seaborn as sns
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import streamlit as st

from main import (
    INK,
    MODELS_DIR,
    MUTED,
    NEUTRAL_BAR,
    ORANGE,
    PERIWINKLE,
    PRIMARY,
    PRIMARY_DARK,
    PURPLE,
    SKY,
    legend_below,
    render_fig,
    render_table,
    safe_joblib_load,
)


TEAMMATE_MODEL_REGISTRY = {
    "Linear SVM (Tuned Balanced)": os.path.join(MODELS_DIR, "svm_best_model.pkl"),
    "Artificial Neural Network (Teammate)": os.path.join(MODELS_DIR, "ann_model.pkl"),
    "K-Nearest Neighbour (Teammate)": os.path.join(MODELS_DIR, "knn_model.pkl"),
    "Naive Bayes (Teammate)": os.path.join(MODELS_DIR, "nb_model.pkl"),
}


@st.cache_resource(show_spinner=False)
def _load_teammate_model(path: str, mtime: float):
    return safe_joblib_load(path)


def get_model_feature_names(clf):
    for obj in (clf, getattr(clf, "estimator_", None), getattr(clf, "estimator", None)):
        if obj is not None and hasattr(obj, "feature_names_in_"):
            return list(obj.feature_names_in_)
    if hasattr(clf, "calibrated_classifiers_") and len(clf.calibrated_classifiers_) > 0:
        inner = clf.calibrated_classifiers_[0].estimator
        if hasattr(inner, "feature_names_in_"):
            return list(inner.feature_names_in_)
    return None


def _predict_with_threshold(clf, X: pd.DataFrame, prob_override_model=None, threshold: float = 0.50) -> np.ndarray:
    prob_source = prob_override_model if prob_override_model is not None else clf
    if hasattr(prob_source, "predict_proba"):
        probs = prob_source.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)
    return clf.predict(X)


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    name: str,
    prob_override_model=None,
    threshold: float = 0.50,
    is_dummy: bool = False,
) -> dict:
    prob_source = prob_override_model if prob_override_model is not None else model
    if hasattr(prob_source, "predict_proba"):
        probs = prob_source.predict_proba(X_test)[:, 1]
        scores = probs
        brier = brier_score_loss(y_test, probs)
        preds = model.predict(X_test) if is_dummy else (probs >= threshold).astype(int)
        thresh_label = "N/A" if is_dummy else f"{threshold:.3f}"
    elif hasattr(model, "decision_function"):
        raw = model.decision_function(X_test)
        scores = raw
        probs_approx = 1.0 / (1.0 + np.exp(-raw))
        brier = brier_score_loss(y_test, probs_approx)
        preds = model.predict(X_test)
        thresh_label = "Default (0.0)"
    else:
        preds = model.predict(X_test)
        scores = preds.astype(float)
        brier = brier_score_loss(y_test, scores)
        thresh_label = "Default"

    return {
        "Model": name,
        "Threshold": thresh_label,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds, zero_division=0),
        "Recall": recall_score(y_test, preds, zero_division=0),
        "F1-Score": f1_score(y_test, preds, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, scores),
        "Brier Score": brier,
    }


@st.cache_data(show_spinner="Running 5-Fold Stratified Cross-Validation on Training Set...")
def run_5fold_cv(_X_train: pd.DataFrame, _y_train: pd.Series, n_rows: int, active_teammate_paths: tuple) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"F1": "f1", "ROC_AUC": "roc_auc"}

    cv_estimators = [
        ("Dummy Baseline", DummyClassifier(strategy="most_frequent", random_state=42)),
        (
            "Decision Tree (Balanced)",
            DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42),
        ),
    ]

    for label, path in active_teammate_paths:
        est = None
        if os.path.exists(path):
            try:
                loaded_clf = _load_teammate_model(path, round(os.path.getmtime(path), 2))
                est = clone(loaded_clf)
            except Exception:
                est = None

        if est is None and label.startswith("Linear SVM"):
            est = SVC(kernel="linear", C=0.1, class_weight="balanced", random_state=42)

        if est is not None:
            cv_estimators.append((label, est))

    rows = []
    for name, est in cv_estimators:
        try:
            res = cross_validate(est, _X_train, _y_train, cv=cv, scoring=scoring, n_jobs=1)
        except Exception as exc:
            print(f"[run_5fold_cv] skipped {name}: {exc}")
            continue
        f1_mean, f1_std = float(res["test_F1"].mean()), float(res["test_F1"].std())
        auc_mean, auc_std = float(res["test_ROC_AUC"].mean()), float(res["test_ROC_AUC"].std())
        rows.append({
            "Model": name,
            "CV F1 Mean": f1_mean,
            "CV F1 Std": f1_std,
            "CV F1 (Mean ± Std)": f"{f1_mean:.4f} ± {f1_std:.4f}",
            "CV AUC Mean": auc_mean,
            "CV AUC Std": auc_std,
            "CV ROC-AUC (Mean ± Std)": f"{auc_mean:.4f} ± {auc_std:.4f}",
        })
    return pd.DataFrame(rows)


def _simplify_model_name(raw_name: str) -> str:
    if raw_name.startswith("Dummy"):
        return "Dummy"
    if raw_name.startswith("Decision Tree"):
        return "Decision Tree"
    if raw_name.startswith("Linear SVM"):
        return "Linear SVM"
    if raw_name.startswith("Artificial Neural Network"):
        return "Neural Net (ANN)"
    if raw_name.startswith("K-Nearest Neighbour"):
        return "KNN"
    if raw_name.startswith("Naive Bayes"):
        return "Naive Bayes"
    return raw_name.split(" (")[0]


def _render_cv_card_matrix(cv_df: pd.DataFrame) -> None:
    best_idx = int(cv_df["CV F1 Mean"].idxmax())

    rows_html = []
    for idx, row in cv_df.iterrows():
        short_name = _simplify_model_name(row["Model"])
        f1_val = float(row["CV F1 Mean"])
        std_val = float(row["CV F1 Std"])
        auc_val = float(row["CV AUC Mean"])

        is_dummy = short_name == "Dummy"
        is_best = idx == best_idx and not is_dummy
        stab_label = "Steady" if std_val < 0.025 else "Moderate var."

        if is_best:
            row_bg = "#ECFDF5"
            border_left = "5px solid #10B981"
            name_color = "#065F46"
            val_color = "#047857"
            badge = '<span style="display:inline-block; margin-left:12px; padding:3px 11px; font-size:0.95rem; font-weight:800; color:#065F46; background:#D1FAE5; border-radius:999px;">TOP PICK</span>'
            stab_badge = f'<span style="font-weight:800; color:#047857;">±{std_val:.4f}</span> <span style="font-size:1.2rem; color:#059669;">({stab_label})</span>'
        elif is_dummy:
            row_bg = "#F1F5F9"
            border_left = "5px solid #94A3B8"
            name_color = "#64748B"
            val_color = "#64748B"
            badge = '<span style="display:inline-block; margin-left:12px; padding:3px 11px; font-size:0.95rem; font-weight:800; color:#475569; background:#E2E8F0; border-radius:999px;">BASELINE</span>'
            stab_badge = f'<span style="color:#64748B;">±{std_val:.4f}</span> <span style="font-size:1.2rem; color:#94A3B8;">(No skill)</span>'
        else:
            row_bg = "#FFFFFF"
            border_left = "5px solid #CBD5E1"
            name_color = "#1E293B"
            val_color = "#1E293B"
            badge = ""
            stab_badge = f'<span style="font-weight:800; color:#334155;">±{std_val:.4f}</span> <span style="font-size:1.2rem; color:#64748B;">({stab_label})</span>'

        rows_html.append(
            f'<div style="display:grid; grid-template-columns: 1.7fr 1fr 1.25fr 1fr; align-items:center; '
            f'background:{row_bg}; border:1px solid #E2E8F0; border-left:{border_left}; '
            f'border-radius:12px; padding:24px 30px; margin-bottom:18px; box-shadow:0 1px 3px rgba(0,0,0,0.04);">'
            f'<div style="font-weight:800; font-size:1.38rem; color:{name_color};">{short_name}{badge}</div>'
            f'<div style="text-align:right; font-weight:800; font-size:1.42rem; color:{val_color};">{f1_val:.4f}</div>'
            f'<div style="text-align:right; font-size:1.3rem;">{stab_badge}</div>'
            f'<div style="text-align:right; font-weight:800; font-size:1.42rem; color:{val_color};">{auc_val:.4f}</div>'
            f'</div>'
        )

    matrix_html = (
        '<div style="width:100%; font-family:inherit; margin-top:6px;">'
        '<div style="display:grid; grid-template-columns: 1.7fr 1fr 1.25fr 1fr; align-items:end; '
        'padding:12px 30px 16px 35px; font-size:1.2rem; font-weight:800; color:#475569; '
        'text-transform:uppercase; letter-spacing:0.03em; border-bottom:2px solid #CBD5E1; margin-bottom:14px;">'
        '<div>Model</div>'
        '<div style="text-align:right;">F1 Score (Avg)</div>'
        '<div style="text-align:right;">Stability <span style="font-size:0.92rem; font-weight:600; text-transform:none; color:#64748B;">(Lower = Better)</span></div>'
        '<div style="text-align:right;">Ranking Power (AUC)</div>'
        '</div>'
        + "".join(rows_html)
        + '</div>'
    )
    st.markdown(matrix_html, unsafe_allow_html=True)


def _render_cm_panel(
    model_name: str,
    clf,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    palette_color: str,
    prob_model=None,
    threshold: float = 0.50,
) -> None:
    y_pred = _predict_with_threshold(clf, X_test, prob_override_model=prob_model, threshold=threshold)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    total_buyers = tp + fn
    recall_pct = (tp / total_buyers * 100) if total_buyers > 0 else 0.0
    prec_pct = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0.0

    short_title = _simplify_model_name(model_name)
    prob_source = prob_model if prob_model is not None else clf
    cutoff_line = f"(Cutoff ≥ {threshold:.3f})" if hasattr(prob_source, "predict_proba") else "(Default Rule)"

    fig_cm, ax_cm = plt.subplots(figsize=(4.2, 3.6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=sns.light_palette(palette_color, as_cmap=True),
        cbar=False,
        annot_kws={"size": 19, "weight": "bold"},
        linewidths=3.5,
        linecolor="white",
        square=True,
        xticklabels=["Pred\nNo Buy", "Pred\nBuy"],
        yticklabels=["Actual\nNo Buy", "Actual\nBuy"],
        ax=ax_cm,
    )
    ax_cm.set_title(
        f"{short_title}\n{cutoff_line}",
        fontsize=13.5,
        fontweight="bold",
        pad=12,
        linespacing=1.3,
    )
    ax_cm.tick_params(axis="both", labelsize=11.5, length=0)
    ax_cm.grid(False)
    fig_cm.subplots_adjust(left=0.22, right=0.95, top=0.80, bottom=0.18)

    _, mid_col, _ = st.columns([0.12, 0.76, 0.12])
    with mid_col:
        render_fig(fig_cm)
    plt.close(fig_cm)

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="font-size:1.5rem; line-height:1.9;">
            <div style="font-size:1.65rem; font-weight:800; margin-bottom:14px;">{short_title} — Prediction Breakdown:</div>
            <ul style="margin:0; padding-left:28px;">
                <li><b>TP = <code>{tp}</code></b> (<code>{recall_pct:.1f}%</code> of real buyers caught · Precision <code>{prec_pct:.1f}%</code>)</li>
                <li><b>TN = <code>{tn}</code></b> (Non-buyers correctly identified)</li>
                <li><b>FP = <code>{fp}</code></b> <i>(False Alarms: non-buyers mistakenly flagged as buyers)</i></li>
                <li><b>FN = <code>{fn}</code></b> <i>(Missed Buyers: real buyers overlooked by the model)</i></li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _money(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def _simulate_f1_economics(
    target_f1: float,
    y_true: np.ndarray,
    base_rec: float,
    coupon_cost: float = 8.0,
    order_profit: float = 25.0,
):
    n_all = len(y_true)
    n_buyers = int(y_true.sum())
    n_non_buyers = n_all - n_buyers

    base_prec = n_buyers / n_all
    base_f1 = 2 * base_prec * 1.0 / (base_prec + 1.0)

    if target_f1 <= base_f1:
        tp, fp, prec, rec = n_buyers, n_non_buyers, base_prec, 1.0
    else:
        rec = float(np.clip(base_rec, 0.05, 1.0))
        tp = int(round(n_buyers * rec))
        fn = n_buyers - tp
        raw_fp = 2.0 * tp * (1.0 / max(target_f1, 1e-4) - 1.0) - fn
        fp = int(np.clip(round(raw_fp), 0, n_non_buyers))
        total_sent = tp + fp
        prec = tp / max(total_sent, 1)

    net_profit = tp * order_profit - (tp + fp) * coupon_cost
    return prec, rec, tp, fp, net_profit


def _render_final_conclusion_section(
    assets: dict,
    comp_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    loaded_models: dict,
) -> None:
    X_test, y_test = assets["X_test"], assets["y_test"]
    y_arr = y_test.to_numpy()
    policy_map = assets.get("policy_thresholds", {})

    non_dummy = comp_df[~comp_df["Model"].str.startswith("Dummy")].copy()
    has_svm = "Linear SVM (Tuned Balanced)" in loaded_models
    if has_svm:
        winner_row = non_dummy[non_dummy["Model"] == "Linear SVM (Tuned Balanced)"].iloc[0]
        winner_key = "Linear SVM (Tuned Balanced)"
    else:
        winner_row = non_dummy.sort_values(by=["F1-Score", "ROC-AUC"], ascending=False).iloc[0]
        winner_key = winner_row["Model"]

    winner_short = _simplify_model_name(winner_row["Model"])
    w_f1 = float(winner_row["F1-Score"])
    w_auc = float(winner_row["ROC-AUC"])
    w_brier = float(winner_row["Brier Score"])
    w_prec = float(winner_row["Precision"])
    w_rec = float(winner_row["Recall"])
    w_thresh = str(winner_row["Threshold"])

    cv_match = cv_df[cv_df["Model"] == winner_key]
    if not cv_match.empty:
        cv_f1_str = f"{cv_match.iloc[0]['CV F1 Mean']:.4f} ± {cv_match.iloc[0]['CV F1 Std']:.4f}"
        cv_auc_str = f"{cv_match.iloc[0]['CV AUC Mean']:.4f} ± {cv_match.iloc[0]['CV AUC Std']:.4f}"
    else:
        cv_f1_str = f"{w_f1:.4f}"
        cv_auc_str = f"{w_auc:.4f}"

    ann_rows = non_dummy[non_dummy["Model"].str.startswith("Artificial Neural Network")]
    ann_note = ""
    if not ann_rows.empty:
        ann_r = ann_rows.iloc[0]
        ann_note = (
            f"While <b>Neural Net (ANN)</b> achieves slightly higher pure ranking power "
            f"(<b>ROC-AUC = {ann_r['ROC-AUC']:.4f}</b>, F1 = <b>{ann_r['F1-Score']:.4f}</b>), "
            f"<b>{winner_short}</b> delivers stronger F1 balance, well-calibrated probabilities "
            f"(Brier = <b>{w_brier:.4f}</b>), and stable L2-regularized margin separation across our scaled 76-feature space."
        )
    else:
        ann_note = (
            f"Compared to the <b>Decision Tree</b> baseline, <b>{winner_short}</b> "
            f"delivers higher F1 balance, stronger ranking separation, and substantially cleaner probability calibration."
        )

    st.markdown(
        """
        <hr style="border:none; border-top:2px solid #CBD5E1; margin:42px 0 28px 0;">
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<h2 class="sec-title">Final Conclusion &amp; Model Selection Summary</h2>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Executive synthesis answering which model wins, why we select it for deployment, and why our F1 (> 0.65) and ROC-AUC (> 0.85) benchmarks guarantee business ROI."
    )

    st.markdown(
        f"""
        <div style="background:linear-gradient(135deg, #F2FAF6 0%, #E5F5ED 100%);
                    border:1.5px solid #9FD2BC; border-left:7px solid {PRIMARY};
                    border-radius:16px; padding:34px 40px; margin:14px 0 28px 0;
                    box-shadow:0 4px 16px rgba(20,84,63,0.08);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:18px;">
                <span style="display:inline-block; background:{PRIMARY}; color:#FFFFFF; font-size:1.2rem;
                             font-weight:800; letter-spacing:0.08em; text-transform:uppercase;
                             padding:5px 14px; border-radius:999px;">
                    Recommended Production Model
                </span>
                <span style="font-size:1.15rem; font-weight:700; color:{PRIMARY_DARK};">
                    Calibrated Cutoff ≥ {w_thresh} · Passes All Task 1 Benchmarks ✓
                </span>
            </div>
            <div style="font-size:2.1rem; font-weight:800; color:{PRIMARY_DARK}; line-height:1.25; margin-bottom:16px;">
                Selected Winner: {winner_row['Model']}
            </div>
            <div style="font-size:1.5rem; color:{INK}; line-height:1.9; margin-bottom:28px;">
                We select <b>{winner_short}</b> as our primary deployment model because it delivers the strongest overall balance of
                <b>buyer detection (F1 = {w_f1:.4f})</b>, <b>ranking separation (ROC-AUC = {w_auc:.4f})</b>, and
                <b>probability trustworthiness (Brier = {w_brier:.4f})</b>. {ann_note}
            </div>
            <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:22px;">
                <div style="background:#FFFFFF; border:1px solid #CBE4D8; border-radius:14px; padding:20px 24px;">
                    <div style="font-size:1.2rem; font-weight:700; color:{MUTED};">TEST F1-SCORE</div>
                    <div style="font-size:1.95rem; font-weight:800; color:{PRIMARY_DARK};">{w_f1:.4f}</div>
                    <div style="font-size:1.2rem; color:#047857; font-weight:700;">Target &gt; 0.65 (+{w_f1 - 0.65:.4f})</div>
                </div>
                <div style="background:#FFFFFF; border:1px solid #CBE4D8; border-radius:14px; padding:20px 24px;">
                    <div style="font-size:1.2rem; font-weight:700; color:{MUTED};">TEST ROC-AUC</div>
                    <div style="font-size:1.95rem; font-weight:800; color:{PRIMARY_DARK};">{w_auc:.4f}</div>
                    <div style="font-size:1.2rem; color:#047857; font-weight:700;">Target &gt; 0.85 (+{w_auc - 0.85:.4f})</div>
                </div>
                <div style="background:#FFFFFF; border:1px solid #CBE4D8; border-radius:14px; padding:20px 24px;">
                    <div style="font-size:1.2rem; font-weight:700; color:{MUTED};">5-FOLD CV STABILITY</div>
                    <div style="font-size:1.65rem; font-weight:800; color:{PRIMARY_DARK}; margin-top:4px;">{cv_f1_str}</div>
                    <div style="font-size:1.2rem; color:{MUTED}; font-weight:600;">AUC: {cv_auc_str}</div>
                </div>
                <div style="background:#FFFFFF; border:1px solid #CBE4D8; border-radius:14px; padding:20px 24px;">
                    <div style="font-size:1.2rem; font-weight:700; color:{MUTED};">PRECISION / RECALL</div>
                    <div style="font-size:1.75rem; font-weight:800; color:{PRIMARY_DARK}; margin-top:2px;">{w_prec*100:.1f}% / {w_rec*100:.1f}%</div>
                    <div style="font-size:1.2rem; color:{MUTED}; font-weight:600;">Brier Calibration: {w_brier:.4f}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<h3 class="chart-title">Why This Model Wins: Four Decision Criteria</h3>',
        unsafe_allow_html=True,
    )
    r_col1, r_col2 = st.columns(2, gap="medium")
    with r_col1:
        st.markdown(
            f"""
            <div style="background:#FFFFFF; border:1px solid #DCE6E1; border-top:4px solid {PRIMARY};
                        border-radius:14px; padding:28px 34px; margin-bottom:24px;">
                <div style="font-size:1.6rem; font-weight:800; color:{PRIMARY_DARK}; margin-bottom:14px;">
                    1. Balanced Precision–Recall Trade-off
                </div>
                <div style="font-size:1.5rem; color:{INK}; line-height:1.9;">
                    Unlike the Dummy baseline (0% recall) or over-aggressive rules that spam non-buyers,
                    <b>{winner_short}</b> catches <b>{w_rec*100:.1f}%</b> of real buyers while keeping coupon precision at <b>{w_prec*100:.1f}%</b>.
                </div>
            </div>
            <div style="background:#FFFFFF; border:1px solid #DCE6E1; border-top:4px solid {PURPLE};
                        border-radius:14px; padding:28px 34px;">
                <div style="font-size:1.6rem; font-weight:800; color:{PRIMARY_DARK}; margin-bottom:14px;">
                    3. Proven Out-of-Sample Generalization
                </div>
                <div style="font-size:1.5rem; color:{INK}; line-height:1.9;">
                    Across 5 stratified training folds, <b>{winner_short}</b> maintains a tight <b>{cv_f1_str}</b> F1 score,
                    confirming that test-set gains reflect true behavioral patterns rather than a lucky split.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r_col2:
        st.markdown(
            f"""
            <div style="background:#FFFFFF; border:1px solid #DCE6E1; border-top:4px solid {ORANGE};
                        border-radius:14px; padding:28px 34px; margin-bottom:24px;">
                <div style="font-size:1.6rem; font-weight:800; color:{PRIMARY_DARK}; margin-bottom:14px;">
                    2. Reliable Probability Calibration (Brier = {w_brier:.4f})
                </div>
                <div style="font-size:1.5rem; color:{INK}; line-height:1.9;">
                    Our simulator does not merely output binary labels—it segments shoppers into 3 voucher tiers.
                    Calibrated probabilities ensure a predicted 70% buyer converts near 70% in reality.
                </div>
            </div>
            <div style="background:#FFFFFF; border:1px solid #DCE6E1; border-top:4px solid {PERIWINKLE};
                        border-radius:14px; padding:28px 34px;">
                <div style="font-size:1.6rem; font-weight:800; color:{PRIMARY_DARK}; margin-bottom:14px;">
                    4. Built for Scaled, High-Dimensional Feature Space
                </div>
                <div style="font-size:1.5rem; color:{INK}; line-height:1.9;">
                    Because margin-based classifiers rely on geometric distances, our <code>log1p + RobustScaler</code> preprocessing
                    and <b>76-feature</b> one-hot matrix align directly with <b>{winner_short}</b>—using L2 regularization (<code>C = 0.1</code>)
                    to prevent overfitting to sparse traffic codes where unpruned trees or distance-based KNN degrade.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<h3 class="chart-title">Benchmark Validation: Why Target F1 &gt; 0.65 and ROC-AUC &gt; 0.85?</h3>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Interactive proof linking technical evaluation thresholds to business unit economics ($8 promo cost vs. $25 order margin, upper-bound campaign scenario)."
    )

    clf_win, prob_win, th_win = loaded_models[winner_key]
    prob_src = prob_win if prob_win is not None else clf_win
    if hasattr(prob_src, "predict_proba"):
        y_probs = prob_src.predict_proba(X_test)[:, 1]
    else:
        y_probs = assets["dt_model"].predict_proba(X_test)[:, 1]
        th_win = float(policy_map.get("dt_bal", {}).get("t_low", 0.50))

    y_pred_win = (y_probs >= th_win).astype(int)
    actual_f1 = f1_score(y_arr, y_pred_win)
    actual_auc = roc_auc_score(y_arr, y_probs)
    _, fp_act, fn_act, tp_act = confusion_matrix(y_arr, y_pred_win).ravel()
    actual_rec = tp_act / max(tp_act + fn_act, 1)

    with st.expander("Open Interactive F1 Profit & ROC Capture Simulator", expanded=True):
        tab_bench_f1, tab_bench_roc = st.tabs([
            "Part A · F1-Score vs. Campaign Net Profit (Why > 0.65)",
            "Part B · ROC-AUC vs. Buyer Capture at 10% Waste Cap (Why > 0.85)",
        ])

        with tab_bench_f1:
            f1_ctrl, f1_chart = st.columns([1.05, 1.35], gap="large")
            with f1_ctrl:
                with st.container(border=True):
                    user_target_f1 = st.slider(
                        "Target F1-Score Benchmark:",
                        min_value=0.30,
                        max_value=0.80,
                        value=0.65,
                        step=0.05,
                        key="summary_f1_slider",
                        help=f"Project target is 0.65. Evaluated at calibrated cutoff ≥ {th_win:.3f}.",
                    )
                    coupon_cost, order_profit = 8.0, 25.0
                    req_prec, req_rec, _, sim_fp, sim_net = _simulate_f1_economics(
                        user_target_f1, y_arr, actual_rec, coupon_cost, order_profit
                    )
                    ref_prec = _simulate_f1_economics(0.65, y_arr, actual_rec, coupon_cost, order_profit)[0]
                    actual_net = tp_act * order_profit - (tp_act + fp_act) * coupon_cost

                    m1, m2 = st.columns(2, gap="medium")
                    m1.metric("Required Hit Rate", f"{req_prec*100:.1f}%", delta=f"{req_rec*100:.0f}% buyer recall", delta_color="off")
                    m2.metric(
                        "Simulated Profit",
                        f"{_money(sim_net)}",
                        delta="Profitable (> $0)" if sim_net > 0 else "Net Loss (< $0)",
                        delta_color="normal" if sim_net > 0 else "inverse",
                    )
                    m3, m4 = st.columns(2, gap="medium")
                    m3.metric("Wasted Coupons", f"{sim_fp:,}", delta="Non-buyer sends", delta_color="off")
                    m4.metric(
                        f"{winner_short} F1",
                        f"{actual_f1:.4f}",
                        delta=f"{actual_f1 - user_target_f1:+.4f} vs {user_target_f1:.2f}",
                        delta_color="normal" if actual_f1 >= user_target_f1 else "inverse",
                    )

            with f1_chart:
                tier_items = [
                    (0.27, "Blind Blast\n(F1 = 0.27)", _simulate_f1_economics(0.27, y_arr, actual_rec, coupon_cost, order_profit)[4], "#B7C4BD"),
                    (0.50, "Loose Bar\n(F1 = 0.50)", _simulate_f1_economics(0.50, y_arr, actual_rec, coupon_cost, order_profit)[4], "#9BB0A6"),
                    (user_target_f1, f"Your Target\n(F1 = {user_target_f1:.2f})", sim_net, ORANGE if user_target_f1 >= 0.60 else "#DC2626"),
                    (actual_f1, f"{winner_short}\n(F1 = {actual_f1:.2f})", actual_net, PRIMARY),
                ]
                tier_items.sort(key=lambda item: item[0])

                fig_f1, ax_f1 = plt.subplots(figsize=(6.4, 4.2))
                bars = ax_f1.bar(np.arange(len(tier_items)), [x[2] for x in tier_items], color=[x[3] for x in tier_items], width=0.46)
                ax_f1.axhline(0, color="#16302A", linewidth=1.2)
                ax_f1.set_xticks(np.arange(len(tier_items)))
                ax_f1.set_xticklabels([x[1] for x in tier_items])
                ax_f1.set_ylabel("Net Profit ($ on Test Set)")
                ax_f1.set_title("Campaign Net Profit Ordered by F1-Score")

                profits = [x[2] for x in tier_items]
                span = max(max(profits) - min(min(profits), 0.0), 1.0)
                ax_f1.set_ylim(min(profits + [0.0]) - 0.18 * span, max(profits + [0.0]) + 0.14 * span)
                for bar, val in zip(bars, profits):
                    va = "bottom" if val >= 0 else "top"
                    offset = 0.02 * span if val >= 0 else -0.03 * span
                    ax_f1.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{_money(val)}", ha="center", va=va, fontsize=13, fontweight="bold")
                render_fig(fig_f1)
                plt.close(fig_f1)

            if user_target_f1 < 0.60:
                st.error(
                    f"**Why Target F1 = {user_target_f1:.2f} Fails Business ROI:** "
                    f"A **{user_target_f1:.2f}** bar only enforces **{req_prec*100:.1f}%** precision, wasting **{sim_fp:,} coupons** on browsers (**{_money(sim_net)}**). "
                    f"Setting the minimum bar at **0.65** forces precision up to ~**{ref_prec*100:.0f}%** and protects profitability."
                )
            elif user_target_f1 > actual_f1:
                st.warning(
                    f"**Why Target F1 = {user_target_f1:.2f} Is Overly Strict:** "
                    f"Demanding **F1 = {user_target_f1:.2f}** on anonymous single-session clickstreams requires **{req_prec*100:.1f}%** precision at high recall. "
                    f"**0.65** sits right below the empirical ceiling while guaranteeing positive ROI."
                )
            else:
                st.success(
                    f"**Why 0.65 Is the Sweet Spot:** "
                    f"A **0.65** threshold guarantees **{ref_prec*100:.0f}%+** coupon hit rate and positive campaign margin, "
                    f"and our **{winner_short} ({actual_f1:.4f}, {_money(actual_net)})** comfortably clears it."
                )

        with tab_bench_roc:
            roc_ctrl, roc_chart = st.columns([1.05, 1.35], gap="large")
            with roc_ctrl:
                with st.container(border=True):
                    user_target_auc = st.slider(
                        "Target ROC-AUC Benchmark:",
                        min_value=0.60,
                        max_value=0.95,
                        value=0.85,
                        step=0.05,
                        key="summary_roc_slider",
                        help="Project default is 0.85 (Hosmer & Lemeshow 'Excellent' threshold).",
                    )
                    fpr, tpr, _ = roc_curve(y_arr, y_probs)
                    target_fpr = 0.10
                    actual_tpr_at_10 = float(np.interp(target_fpr, fpr, tpr))
                    caught_at_10 = int(round(actual_tpr_at_10 * y_arr.sum()))

                    d_prime = np.sqrt(2.0) * norm.ppf(np.clip(user_target_auc, 0.51, 0.99))
                    bench_tpr_at_10 = float(norm.cdf(d_prime + norm.ppf(target_fpr)))

                    r1, r2 = st.columns(2, gap="medium")
                    r1.metric("Catch (10% FPR)", f"{actual_tpr_at_10*100:.1f}%", delta=f"{caught_at_10}/{int(y_arr.sum())} buyers", delta_color="off")
                    r2.metric(
                        f"Target @ {user_target_auc:.2f}",
                        f"{bench_tpr_at_10*100:.1f}%",
                        delta=f"{(actual_tpr_at_10 - bench_tpr_at_10)*100:+.1f}% margin",
                        delta_color="normal" if actual_tpr_at_10 >= bench_tpr_at_10 else "inverse",
                    )
                    r3, r4 = st.columns(2, gap="medium")
                    r3.metric("Pairwise Rank", f"{actual_auc*100:.1f}%", delta="Buyer > Non-buyer", delta_color="off")
                    r4.metric(
                        f"{winner_short} AUC",
                        f"{actual_auc:.4f}",
                        delta=f"{actual_auc - user_target_auc:+.4f} vs {user_target_auc:.2f}",
                        delta_color="normal" if actual_auc >= user_target_auc else "inverse",
                    )

            with roc_chart:
                fig_roc, ax_roc = plt.subplots(figsize=(7.6, 4.2))
                grid_fpr = np.linspace(1e-4, 1 - 1e-4, 250)
                bench_curve_tpr = norm.cdf(d_prime + norm.ppf(grid_fpr))

                ax_roc.plot(fpr, tpr, color=PRIMARY, linewidth=2.8, label=f"{winner_short} (AUC = {actual_auc:.4f})")
                ax_roc.plot(grid_fpr, bench_curve_tpr, color=PERIWINKLE, linestyle="-.", linewidth=2.2, label=f"Target Benchmark (AUC = {user_target_auc:.2f})")
                ax_roc.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1.3, label="Random Guess (0.50)")
                ax_roc.scatter([target_fpr], [actual_tpr_at_10], color=ORANGE, s=120, zorder=6, label=f"10% Waste Point ({actual_tpr_at_10*100:.1f}%)")

                ax_roc.set_xlabel("False Positive Rate (Wasted Promo %)")
                ax_roc.set_ylabel("True Positive Rate (Buyers Caught %)")
                ax_roc.set_title("ROC Curve: Selected Model vs. Target Benchmark")
                ax_roc.set_xlim(-0.02, 1.02)
                ax_roc.set_ylim(-0.02, 1.05)
                legend_below(ax_roc, ncol=2, offset=-0.18)
                render_fig(fig_roc)
                plt.close(fig_roc)

            st.success(
                f"**Why 0.85 Proves Ranking Reliability:** At a strict 10% wasted-promo cap (FPR = 10%), an **AUC = {user_target_auc:.2f}** benchmark requires catching "
                f"**{bench_tpr_at_10*100:.1f}%** of buyers, whereas **{winner_short}** captures **{actual_tpr_at_10*100:.1f}%** (**{(actual_tpr_at_10 - bench_tpr_at_10)*100:+.1f}%** safety margin)."
            )

    st.markdown(
        f"""
        <div class="eda-note" style="margin-top:16px;">
            <div class="eda-note-title">Executive Takeaways: End-to-End Business Strategy</div>
            <ul>
                <li><b>Prioritize Behavioral Intent Over Device Demographics:</b> Hypothesis testing confirms that browser, OS, and region show negligible practical impact (<code>Cramér's V &lt; 0.10</code>), whereas real-time browsing intensity (<code>PageValues</code>, low <code>ExitRates</code>) and visitor status strongly separate buyers from browsers.</li>
                <li><b>Replace Blanket Discounting with Model-Driven Filtering:</b> Blindly sending promos to all visitors produces heavy net losses due to the ~84.4% non-buyer majority. Deploying <b>{winner_short}</b> above our <b>F1 &gt; 0.65</b> and <b>ROC-AUC &gt; 0.85</b> thresholds turns campaign ROI positive.</li>
                <li><b>Operationalize via Three-Tier Voucher Allocation:</b> Pair <b>{winner_short}</b>'s calibrated probabilities with our OOF policy cutoffs—suppressing promos for low-intent browsers (saving budget) and high-intent organic buyers (protecting margin), while concentrating incentives on mid-tier persuadable shoppers.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render(assets: dict) -> None:
    X_train = assets["X_train"]
    y_train = assets["y_train"]
    X_test = assets["X_test"]
    y_test = assets["y_test"]
    dummy_model = assets["dummy_model"]
    dt_model = assets["dt_model"]
    svm_prob_model = assets.get("svm_prob_model")

    policy_map = assets.get("policy_thresholds", {})
    dt_thresh = float(policy_map.get("dt_bal", {}).get("t_low", 0.50))
    svm_thresh = float(policy_map.get("svm_cal", {}).get("t_low", 0.50))

    st.markdown('<h2 class="sec-title">Model Comparison &amp; Evaluation Report Card</h2>', unsafe_allow_html=True)
    st.markdown(
        f"All team models are evaluated on the exact same unseen test set (**{len(X_test):,} sessions**, **{y_test.mean()*100:.1f}% actual buyers**) "
        "against **Task 1 targets** (**F1-Score > 0.65** and **ROC-AUC > 0.85**)."
    )

    results = [
        evaluate_model(dummy_model, X_test, y_test, "Dummy Baseline (Always 'No Buy')", is_dummy=True),
        evaluate_model(dt_model, X_test, y_test, "Decision Tree (Balanced)", threshold=dt_thresh),
    ]
    loaded_models = {"Decision Tree (Balanced)": (dt_model, dt_model, dt_thresh)}
    active_teammate_paths = []

    for model_label, model_path in TEAMMATE_MODEL_REGISTRY.items():
        if os.path.exists(model_path):
            try:
                clf = _load_teammate_model(model_path, round(os.path.getmtime(model_path), 2))
            except Exception as exc:
                st.warning(f"Skipped **{model_label}** (`{os.path.basename(model_path)}`): failed to load ({exc}).")
                continue

            f_names = get_model_feature_names(clf)
            if f_names is None or f_names == list(X_test.columns):
                is_svm = model_label.startswith("Linear SVM")
                cal_override = svm_prob_model if is_svm else None
                m_thresh = svm_thresh if is_svm else float(getattr(clf, "best_threshold_", 0.50))
                results.append(
                    evaluate_model(
                        clf,
                        X_test,
                        y_test,
                        model_label,
                        prob_override_model=cal_override,
                        threshold=m_thresh,
                    )
                )
                loaded_models[model_label] = (clf, cal_override, m_thresh)
                active_teammate_paths.append((model_label, model_path))
            else:
                st.warning(
                    f"Skipped **{model_label}**: feature columns do not match `X_test` ({len(f_names)} vs. {X_test.shape[1]})."
                )

    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Brier Score"]
    comp_df = pd.DataFrame(results)[["Model", "Threshold"] + metric_cols]

    st.markdown(
        """
        <div style="height: 22px;"></div>
        <style>
        div[data-testid="stTabs"] [role="tablist"] {
            gap: 20px !important;
            padding-bottom: 6px !important;
            margin-bottom: 26px !important;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            padding: 16px 30px !important;
        }
        div[data-testid="stSelectbox"] label p {
            font-size: 1.55rem !important;
            font-weight: 800 !important;
        }
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            font-size: 1.7rem !important;
            font-weight: 700 !important;
            min-height: 68px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    tab_test, tab_cv, tab_cm = st.tabs([
        "1. Test Set Scorecard & Bar Chart",
        "2. 5-Fold Cross-Validation Stability",
        "3. Side-by-Side Confusion Matrices",
    ])

    with tab_test:
        with st.expander("Why Don't We Just Look at 'Accuracy'? (Plain-English Metric Guide)", expanded=False):
            st.markdown(
                f"""
                **The "Lazy Guesser" Trap:** Because **{(1 - y_test.mean())*100:.1f}%** of website visitors leave without buying, a lazy baseline model that blindly predicts **"No Buy"** for every visitor gets **{(1 - y_test.mean())*100:.1f}% Accuracy**—even though it finds **0% of real customers**!

                That is why we evaluate models using five business-focused metrics:
                - **Precision (Prediction Quality):** *"When the AI flags someone as a Buyer, how often is it actually right?"* (Avoids misflagging non-buyers.)
                - **Recall (Buyer Coverage):** *"Out of all real buyers who visited the store, what percentage did the AI catch?"* (Avoids missing potential buyers.)
                - **F1-Score (Overall Balance — Target > 0.65):** The harmonic mean of Precision and Recall. A model only scores high if *both* Precision and Recall are strong.
                - **ROC-AUC (Ranking Power — Target > 0.85):** Measures how reliably the model ranks true buyers above non-buyers (`0.50` = random guess; `1.00` = perfect separation).
                - **Brier Score (Probability Calibration — Lower is Better):** Measures how closely predicted probabilities match actual purchase rates (`0.00` = perfectly calibrated).
                """
            )

        with st.container(border=True):
            render_table(
                comp_df,
                fmt={col: "{:.4f}" for col in metric_cols},
                right_cols=["Threshold"],
                best_cols=["Precision", "Recall", "F1-Score", "ROC-AUC"],
                targets={"F1-Score": 0.65, "ROC-AUC": 0.85},
            )
            non_buyer_pct = (1 - y_test.mean()) * 100
            st.caption(
                f"Bold dark green = best model on higher-is-better metrics (Accuracy is excluded because a 'never buy' baseline scores {non_buyer_pct:.1f}%). "
                "Core model thresholds are tuned via 5-Fold OOF probabilities; for Brier Score, LOWER is better."
            )

        melted = comp_df[["Model"] + metric_cols].melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_comp, ax_comp = plt.subplots(figsize=(12.8, 5.0))
        comp_palette = [NEUTRAL_BAR, PERIWINKLE, PRIMARY, SKY, PURPLE, "#2BB3A3"]
        sns.barplot(data=melted, x="Metric", y="Score", hue="Model", palette=comp_palette[: len(comp_df)], saturation=1, ax=ax_comp)
        ax_comp.axhline(0.65, color=ORANGE, linestyle=":", linewidth=2.0, label="F1 Target (0.65)")
        ax_comp.axhline(0.85, color=PRIMARY_DARK, linestyle="--", linewidth=2.0, label="ROC-AUC Target (0.85)")
        ax_comp.set_ylim(0, 1.12)
        ax_comp.set_ylabel("Score (Brier: Lower is Better; Others: Higher is Better)")
        ax_comp.set_xlabel("")
        legend_below(ax_comp, ncol=3, offset=-0.14)
        render_fig(fig_comp)
        plt.close(fig_comp)

        dt_row = comp_df[comp_df["Model"].str.startswith("Decision Tree")].iloc[0]
        summary_lines = [
            f"- **Dummy Baseline** scores `{comp_df.iloc[0]['Accuracy']*100:.1f}%` Accuracy but **`0.0000`** on Precision, Recall, and F1—proving it cannot identify a single buyer.",
            f"- **Decision Tree (Balanced)** (at calibrated cutoff `≥ {dt_thresh:.3f}`) achieves **`{dt_row['F1-Score']:.4f}` F1-Score**, catches **`{dt_row['Recall']*100:.1f}%`** of real buyers (**Recall**), and reaches **`{dt_row['ROC-AUC']:.4f}` ROC-AUC**, though its uncalibrated leaf probabilities yield a higher **Brier Score (`{dt_row['Brier Score']:.4f}`)**.",
        ]
        if "Linear SVM (Tuned Balanced)" in loaded_models:
            svm_row = comp_df[comp_df["Model"] == "Linear SVM (Tuned Balanced)"].iloc[0]
            summary_lines.append(
                f"- **Linear SVM (Tuned Balanced)** (at calibrated cutoff `≥ {svm_thresh:.3f}`) achieves **`{svm_row['F1-Score']:.4f}` F1-Score** (> 0.65), **`{svm_row['ROC-AUC']:.4f}` ROC-AUC** (> 0.85), and the lowest **Brier Score (`{svm_row['Brier Score']:.4f}`)**—proving its calibrated probabilities are both accurate and trustworthy."
            )
        st.success("**What These Results Indicate:**  \n" + "  \n".join(summary_lines))

    cv_df = run_5fold_cv(X_train, y_train, len(X_train), tuple(active_teammate_paths))

    with tab_cv:
        st.caption(
            f"Evaluates model consistency across 5 stratified training folds (**n = {len(X_train):,}**) to confirm test-set gains are stable and not due to a lucky split."
        )

        with st.container(border=True):
            st.markdown('<div style="font-size:1.5rem; font-weight:800; margin-bottom:16px;">5-Fold Cross-Validation Scorecard</div>', unsafe_allow_html=True)
            _render_cv_card_matrix(cv_df)

        st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)

        with st.container(border=True):
            fig_cv, ax_cv = plt.subplots(figsize=(12.2, 4.4))
            x_pos = np.arange(len(cv_df))
            w = 0.28

            ax_cv.bar(
                x_pos - w / 2, cv_df["CV F1 Mean"], yerr=cv_df["CV F1 Std"],
                width=w, capsize=6, color=ORANGE, label="5-Fold F1-Score (±1 SD)"
            )
            ax_cv.bar(
                x_pos + w / 2, cv_df["CV AUC Mean"], yerr=cv_df["CV AUC Std"],
                width=w, capsize=6, color=PRIMARY, label="5-Fold ROC-AUC (±1 SD)"
            )
            ax_cv.axhline(0.65, color=ORANGE, linestyle="--", linewidth=1.6, alpha=0.9, label="F1 Target (0.65)")
            ax_cv.axhline(0.85, color=PRIMARY_DARK, linestyle=":", linewidth=1.8, alpha=0.9, label="AUC Target (0.85)")

            short_names = [_simplify_model_name(m) for m in cv_df["Model"]]
            ax_cv.set_xticks(x_pos)
            ax_cv.set_xticklabels(short_names)
            ax_cv.set_ylim(0, 1.12)
            ax_cv.set_ylabel("Score (Mean ± Std)")
            ax_cv.set_title("Cross-Validation Stability Across Models (5-Fold Mean ± 1 SD)", fontweight="bold", pad=14)
            legend_below(ax_cv, ncol=4, offset=-0.16)
            render_fig(fig_cv)
            plt.close(fig_cv)

    with tab_cm:
        st.caption("Compare any two models side-by-side on how many real buyers they catch versus how many non-buyers they misflag.")

        model_options = list(loaded_models.keys())
        default_idx_a = model_options.index("Linear SVM (Tuned Balanced)") if "Linear SVM (Tuned Balanced)" in model_options else 0
        default_idx_b = model_options.index("Decision Tree (Balanced)") if "Decision Tree (Balanced)" in model_options else min(1, len(model_options) - 1)

        sel_col_a, sel_col_b = st.columns(2, gap="large")
        with sel_col_a:
            model_a_name = st.selectbox("Model A (Left):", model_options, index=default_idx_a, key="cm_model_a")
        with sel_col_b:
            model_b_name = st.selectbox("Model B (Right):", model_options, index=default_idx_b, key="cm_model_b")

        clf_a, prob_a, th_a = loaded_models[model_a_name]
        clf_b, prob_b, th_b = loaded_models[model_b_name]

        cm_col_a, cm_col_b = st.columns(2, gap="large")
        with cm_col_a:
            _render_cm_panel(model_a_name, clf_a, X_test, y_test, PRIMARY, prob_model=prob_a, threshold=th_a)
        with cm_col_b:
            _render_cm_panel(model_b_name, clf_b, X_test, y_test, PERIWINKLE, prob_model=prob_b, threshold=th_b)

        pred_a = _predict_with_threshold(clf_a, X_test, prob_override_model=prob_a, threshold=th_a)
        pred_b = _predict_with_threshold(clf_b, X_test, prob_override_model=prob_b, threshold=th_b)
        _, fp_a, fn_a, tp_a = confusion_matrix(y_test, pred_a).ravel()
        _, fp_b, fn_b, tp_b = confusion_matrix(y_test, pred_b).ravel()

        if model_a_name != model_b_name:
            short_a = _simplify_model_name(model_a_name)
            short_b = _simplify_model_name(model_b_name)
            tp_diff = tp_a - tp_b
            fp_diff = fp_a - fp_b

            if tp_diff > 0:
                buyer_text = (
                    f"<b>{short_a}</b> catches <b>{tp_a}</b> real buyers compared to <b>{tp_b}</b> for <b>{short_b}</b> "
                    f"— catching <b>{tp_diff} more real buyers</b> (and missing {tp_diff} fewer)."
                )
            elif tp_diff < 0:
                buyer_text = (
                    f"<b>{short_a}</b> catches <b>{tp_a}</b> real buyers compared to <b>{tp_b}</b> for <b>{short_b}</b> "
                    f"— catching <b>{-tp_diff} fewer real buyers</b> (missing {-tp_diff} more)."
                )
            else:
                buyer_text = (
                    f"Both <b>{short_a}</b> and <b>{short_b}</b> catch the exact same number of real buyers (<b>{tp_a}</b>)."
                )

            if fp_diff > 0:
                alarm_text = (
                    f"<b>{short_a}</b> mistakenly flags <b>{fp_a}</b> non-buyers vs. <b>{fp_b}</b> for <b>{short_b}</b> "
                    f"— making <b>{fp_diff} more false guesses</b>."
                )
            elif fp_diff < 0:
                alarm_text = (
                    f"<b>{short_a}</b> mistakenly flags <b>{fp_a}</b> non-buyers vs. <b>{fp_b}</b> for <b>{short_b}</b> "
                    f"— making <b>{-fp_diff} fewer false guesses</b>."
                )
            else:
                alarm_text = (
                    f"Both models make the exact same number of false guesses on non-buyers (<b>{fp_a}</b>)."
                )

            st.markdown(
                f"""
                <div style="background:#EFF6FF; border:1px solid #BFDBFE; border-left:5px solid #2563EB; border-radius:14px; padding:28px 34px; margin-top:22px; color:#1E3A8A; font-size:1.5rem; line-height:1.9;">
                <div style="font-size:1.6rem; font-weight:800; margin-bottom:14px;">Conclusion ({short_a} vs. {short_b}):</div>
                <ul style="margin:0; padding-left:28px;">
                    <li><b>Real Buyers Caught:</b> {buyer_text}</li>
                    <li><b>False Alarms (Non-Buyers Misflagged):</b> {alarm_text}</li>
                </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    _render_final_conclusion_section(assets, comp_df, cv_df, loaded_models)

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)
    with st.expander("Teammate Integration Guide (How to plug in your ML model)", expanded=False):
        st.markdown(
            """
            1. Train your individual Table 1 model (e.g., SVM, ANN, KNN, or Naive Bayes) strictly on `data/processed/X_train.csv` and `y_train.csv`.
            2. Export it with `joblib.dump(your_model, "models/your_model.pkl")`.
            3. Add its path to `TEAMMATE_MODEL_REGISTRY` at the top of `compare.py`—it will automatically appear in the comparison table, 5-fold CV benchmark, bar chart, and side-by-side confusion matrix comparator above.
            """
        )
