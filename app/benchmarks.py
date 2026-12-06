
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy.stats import norm
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve
from main import MUTED, ORANGE, PERIWINKLE, PRIMARY, render_fig


def _money(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def _exit_benchmarks():
    for k in ("view", "focus", "jump"):
        if k in st.query_params:
            del st.query_params[k]
    st.session_state["active_lab"] = None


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


def render(assets: dict) -> None:
    col_back, _ = st.columns([1.2, 5.0])
    with col_back:
        if st.button("← Back to Dashboard", use_container_width=True):
            _exit_benchmarks()
            st.rerun()

    st.markdown(
        '<h2 class="sec-title">Interactive Benchmark Lab: Why Target F1 &gt; 0.65 and ROC-AUC &gt; 0.85?</h2>',
        unsafe_allow_html=True,
    )
    X_test, y_test = assets["X_test"], assets["y_test"]
    y_arr = y_test.to_numpy()
    n_all, n_buy = len(y_arr), int(y_arr.sum())
    st.caption(
        f"Test set N = {n_all:,} sessions ({n_buy:,} actual buyers [{n_buy/n_all*100:.2f}%] vs. "
        f"{n_all-n_buy:,} non-buyers [{(n_all-n_buy)/n_all*100:.2f}%]). "
        "Business unit economics fixed at $8 promo cost per targeted visitor vs. $25 net margin per converted order."
    )
    svm_base = assets["svm_base_model"]
    svm_prob = assets["svm_prob_model"] if assets["svm_prob_model"] is not None else svm_base
    model_name = "Linear SVM"
    policy_map = assets.get("policy_thresholds", {})

    if svm_prob is not None and hasattr(svm_prob, "predict_proba"):
        y_probs = svm_prob.predict_proba(X_test)[:, 1]
        svm_thresh = float(policy_map.get("svm_cal", {}).get("t_low", 0.50))
        y_pred_cal = (y_probs >= svm_thresh).astype(int)
        cutoff_note = f"5-Fold OOF Cutoff ≥ {svm_thresh:.3f}"
    else:
        model_name = "Decision Tree"
        y_probs = assets["dt_model"].predict_proba(X_test)[:, 1]
        svm_thresh = float(policy_map.get("dt_bal", {}).get("t_low", 0.50))
        y_pred_cal = (y_probs >= svm_thresh).astype(int)
        cutoff_note = f"5-Fold OOF Cutoff ≥ {svm_thresh:.3f}"

    actual_f1 = f1_score(y_arr, y_pred_cal)
    actual_auc = roc_auc_score(y_arr, y_probs)

    tn_act, fp_act, fn_act, tp_act = confusion_matrix(y_arr, y_pred_cal).ravel()
    actual_rec = tp_act / max(tp_act + fn_act, 1)

    st.markdown(
        '<h3 class="chart-title">Experiment 1: Tune Target F1-Score &amp; Inspect Campaign ROI</h3>',
        unsafe_allow_html=True,
    )

    f1_ctrl, f1_chart = st.columns([1.08, 1.32], gap="large")
    with f1_ctrl:
        with st.container(border=True):
            user_target_f1 = st.slider(
                "Target F1-Score Benchmark:",
                min_value=0.30,
                max_value=0.80,
                value=0.65,
                step=0.05,
                help=f"Project target is 0.65. Evaluated at calibrated {cutoff_note}.",
            )

            coupon_cost, order_profit = 8.0, 25.0
            req_prec, req_rec, sim_tp, sim_fp, sim_net = _simulate_f1_economics(
                user_target_f1, y_arr, actual_rec, coupon_cost, order_profit
            )
            ref_prec = _simulate_f1_economics(0.65, y_arr, actual_rec, coupon_cost, order_profit)[0]
            actual_net = tp_act * order_profit - (tp_act + fp_act) * coupon_cost

            m1, m2 = st.columns(2, gap="medium")
            m1.metric(
                "Required Hit Rate",
                f"{req_prec*100:.1f}%",
                delta=f"{req_rec*100:.0f}% buyer recall",
                delta_color="off",
            )
            m2.metric(
                "Simulated Profit",
                f"{_money(sim_net)}",
                delta="Profitable (> $0)" if sim_net > 0 else "Net Loss (< $0)",
                delta_color="normal" if sim_net > 0 else "inverse",
            )

            m3, m4 = st.columns(2, gap="medium")
            m3.metric("Wasted Coupons", f"{sim_fp:,}", delta="Non-buyer sends", delta_color="off")
            m4.metric(
                "Our Model F1",
                f"{actual_f1:.4f}",
                delta=f"{actual_f1 - user_target_f1:+.4f} vs {user_target_f1:.2f}",
                delta_color="normal" if actual_f1 >= user_target_f1 else "inverse",
            )

    with f1_chart:
        tier_items = [
            (0.27, "Blind Blast\n(F1 = 0.27)", _simulate_f1_economics(0.27, y_arr, actual_rec, coupon_cost, order_profit)[4], "#B7C4BD"),
            (0.50, "Loose Bar\n(F1 = 0.50)", _simulate_f1_economics(0.50, y_arr, actual_rec, coupon_cost, order_profit)[4], "#9BB0A6"),
            (user_target_f1, f"Your Target\n(F1 = {user_target_f1:.2f})", sim_net, ORANGE if user_target_f1 >= 0.60 else "#DC2626"),
            (actual_f1, f"{model_name}\n(F1 = {actual_f1:.2f})", actual_net, PRIMARY),
        ]
        tier_items.sort(key=lambda item: item[0])

        labels = [x[1] for x in tier_items]
        profits = [x[2] for x in tier_items]
        bar_colors = [x[3] for x in tier_items]

        fig_f1, ax_f1 = plt.subplots(figsize=(6.4, 4.5))
        bars = ax_f1.bar(np.arange(len(labels)), profits, color=bar_colors, width=0.46)
        ax_f1.axhline(0, color="#16302A", linewidth=1.2)
        ax_f1.set_xticks(np.arange(len(labels)))
        ax_f1.set_xticklabels(labels)
        ax_f1.set_ylabel("Net Campaign Profit ($ on Test Set)")
        ax_f1.set_title("Campaign Net Profit Ordered by F1-Score")

        span = max(max(profits) - min(min(profits), 0.0), 1.0)
        y_min = min(profits + [0.0]) - 0.18 * span
        y_max = max(profits + [0.0]) + 0.14 * span
        ax_f1.set_ylim(y_min, y_max)

        for bar, val in zip(bars, profits):
            va = "bottom" if val >= 0 else "top"
            offset = 0.02 * span if val >= 0 else -0.03 * span
            ax_f1.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{_money(val)}",
                ha="center",
                va=va,
                fontsize=13.5,
                fontweight="bold",
            )
        fig_f1.subplots_adjust(bottom=0.18)
        render_fig(fig_f1)
        plt.close(fig_f1)

    if user_target_f1 < 0.60:
        st.error(
            f"**Why Target F1 = {user_target_f1:.2f} Is Too Weak:** "
            f"Setting the bar at **{user_target_f1:.2f}** only requires **{req_prec*100:.1f}%** coupon precision, wasting **{sim_fp:,} coupons** on window-shoppers "
            f"(net outcome: **{_money(sim_net)}**). Raising the minimum bar to **0.65** forces coupon precision up to roughly **{ref_prec*100:.0f}%** or more (at {req_rec*100:.0f}% buyer capture) and protects campaign profitability."
        )
    elif user_target_f1 > actual_f1:
        st.warning(
            f"**Why Target F1 = {user_target_f1:.2f} Is Overly Strict:** "
            f"On anonymous single-session clickstreams without customer purchase history, demanding **F1 = {user_target_f1:.2f}** requires **{req_prec*100:.1f}% precision** at high recall—"
            f"causing even our tuned {model_name} (**{actual_f1:.4f}**) to fail. **0.65** sits right below the empirical ceiling while guaranteeing strong ROI."
        )
    else:
        st.success(
            f"**Optimal Benchmark Zone (Target F1 = {user_target_f1:.2f} | Net Profit = {_money(sim_net)}):** "
            f"Setting the bar in the **0.60 – 0.67** sweet spot (specifically **0.65**) guarantees **{req_prec*100:.1f}%+ coupon hit rate** and **{_money(sim_net)}** net profit, "
            f"while our tuned {model_name} (**{actual_f1:.4f}**, **{_money(actual_net)}**) reliably clears the bar."
        )

    st.markdown(
        '<h3 class="chart-title">Experiment 2: Tune Target ROC-AUC &amp; Verify Ranking Stability</h3>',
        unsafe_allow_html=True,
    )

    roc_ctrl, roc_chart = st.columns([1.08, 1.32], gap="large")
    with roc_ctrl:
        with st.container(border=True):
            user_target_auc = st.slider(
                "Target ROC-AUC Benchmark:",
                min_value=0.60,
                max_value=0.95,
                value=0.85,
                step=0.05,
                help="Project default is 0.85 (Hosmer & Lemeshow 'Excellent' threshold).",
            )

            fpr, tpr, _ = roc_curve(y_arr, y_probs)

            target_fpr = 0.10
            actual_tpr_at_10 = float(np.interp(target_fpr, fpr, tpr))
            caught_at_10 = int(round(actual_tpr_at_10 * y_arr.sum()))

            d_prime = np.sqrt(2.0) * norm.ppf(np.clip(user_target_auc, 0.51, 0.99))
            bench_tpr_at_10 = float(norm.cdf(d_prime + norm.ppf(target_fpr)))

            r1, r2 = st.columns(2, gap="medium")
            r1.metric(
                "Catch (10% FPR)",
                f"{actual_tpr_at_10*100:.1f}%",
                delta=f"{caught_at_10}/{int(y_arr.sum())} caught",
                delta_color="off",
            )
            r2.metric(
                f"Target @ {user_target_auc:.2f}",
                f"{bench_tpr_at_10*100:.1f}%",
                delta=f"{(actual_tpr_at_10 - bench_tpr_at_10)*100:+.1f}% margin",
                delta_color="normal" if actual_tpr_at_10 >= bench_tpr_at_10 else "inverse",
            )

            r3, r4 = st.columns(2, gap="medium")
            r3.metric(
                "Pairwise Rank",
                f"{actual_auc*100:.1f}%",
                delta="Buyer > Non-buyer",
                delta_color="off",
            )
            r4.metric(
                "Our ROC-AUC",
                f"{actual_auc:.4f}",
                delta=f"{actual_auc - user_target_auc:+.4f} vs {user_target_auc:.2f}",
                delta_color="normal" if actual_auc >= user_target_auc else "inverse",
            )

    with roc_chart:
        fig_roc, ax_roc = plt.subplots(figsize=(8.6, 4.6))
        grid_fpr = np.linspace(1e-4, 1 - 1e-4, 250)
        bench_curve_tpr = norm.cdf(d_prime + norm.ppf(grid_fpr))

        ax_roc.plot(fpr, tpr, color=PRIMARY, linewidth=2.8, label=f"Our {model_name} (AUC = {actual_auc:.4f})")
        ax_roc.plot(
            grid_fpr,
            bench_curve_tpr,
            color=PERIWINKLE,
            linestyle="-.",
            linewidth=2.2,
            label=f"Target Benchmark (AUC = {user_target_auc:.2f})",
        )
        ax_roc.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1.3, label="Random Guess (AUC = 0.50)")
        ax_roc.scatter(
            [target_fpr],
            [actual_tpr_at_10],
            color=ORANGE,
            s=130,
            zorder=6,
            label=f"10% Waste Point ({actual_tpr_at_10*100:.1f}%)",
        )

        ax_roc.set_xlabel("False Positive Rate (Wasted Promo %)")
        ax_roc.set_ylabel("True Positive Rate (Buyers Caught %)")
        ax_roc.set_title("ROC Curve: Actual Model vs. Your Target Benchmark")
        ax_roc.set_xlim(-0.02, 1.02)
        ax_roc.set_ylim(-0.02, 1.05)

        ax_roc.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=True,
            facecolor="white",
            edgecolor="#DCE6E1",
            fontsize=11.5,
        )
        render_fig(fig_roc)
        plt.close(fig_roc)

    if user_target_auc < 0.80:
        st.error(
            f"**Why Target ROC-AUC = {user_target_auc:.2f} Is Too Weak:** "
            f"At a strict 10% wasted-promo cap, an AUC = {user_target_auc:.2f} benchmark only requires catching **{bench_tpr_at_10*100:.1f}%** of buyers—leaving too many orders uncaptured. "
            f"Raising the bar to **0.85** ensures strong buyer separation across different promo budgets."
        )
    elif user_target_auc > actual_auc:
        st.warning(
            f"**Why Target ROC-AUC = {user_target_auc:.2f} Exceeds Clickstream Ceiling ({actual_auc:.4f}):** "
            f"Even though our {model_name} achieves an outstanding **{actual_auc:.4f}**, setting the bar at **{user_target_auc:.2f}** demands near-perfect foresight from anonymous browsing logs. "
            f"**0.85** represents the industry 'Excellent' threshold without over-constraining deployment."
        )
    else:
        st.success(
            f"**Optimal Ranking Benchmark (Target ROC-AUC = {user_target_auc:.2f} | Actual = {actual_auc:.4f}):** "
            f"At a conservative 10% wasted-promo rate, a **{user_target_auc:.2f}** benchmark requires catching **{bench_tpr_at_10*100:.1f}%** of buyers, "
            f"and our {model_name} captures **{actual_tpr_at_10*100:.1f}%** (**{(actual_tpr_at_10 - bench_tpr_at_10)*100:+.1f}%** safety margin)—proving reliable ranking across all campaign thresholds."
        )