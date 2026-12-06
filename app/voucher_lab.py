
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from main import (
    INK,
    MODELS_DIR,
    compute_plugin_oof_policy,
    safe_joblib_load,
    MUTED,
    NEUTRAL_BAR,
    ORANGE,
    PRIMARY,
    derive_policy_thresholds,
    legend_below,
    render_fig,
    render_table,
)


def _money(v: float) -> str:
    return f"{'+' if v >= 0 else '-'}${abs(v):,.0f}"


@st.cache_data(show_spinner=False)
def _compute_oof_curves(_probs: np.ndarray, _y_arr: np.ndarray, tag: str, fixed_t_low: float = None) -> dict:
    probs = np.asarray(_probs)
    y_arr = np.asarray(_y_arr)
    pol = derive_policy_thresholds(probs, y_arr)

    if fixed_t_low is not None:
        t_low = float(fixed_t_low)
        grid_hi = np.linspace(round(t_low + 0.15, 4), 0.95, 161)
        t_high = round(t_low + 0.15, 4)
        rule_met = False
        for t in grid_hi:
            m = probs >= t
            if m.sum() >= 30 and y_arr[m].mean() >= 0.75:
                t_high = round(float(t), 4)
                rule_met = True
                break
        preds_low = probs >= t_low
        tp = int((preds_low & (y_arr == 1)).sum())
        fp = int((preds_low & (y_arr == 0)).sum())
        fn = int((~preds_low & (y_arr == 1)).sum())
        best_f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    else:
        t_low, t_high = pol["t_low"], pol["t_high"]
        rule_met = pol.get("t_high_rule_met", True)
        best_f1 = pol["oof_best_f1"]

    grid_low = np.linspace(0.15, 0.75, 121)
    f1_scores, prec_scores, rec_scores = [], [], []
    for t in grid_low:
        preds = probs >= t
        tp = int((preds & (y_arr == 1)).sum())
        fp = int((preds & (y_arr == 0)).sum())
        fn = int((~preds & (y_arr == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_scores.append(f1)
        prec_scores.append(prec)
        rec_scores.append(rec)

    grid_high = np.linspace(t_low + 0.05, 0.92, 88)
    tail_conv_rates = []
    for t in grid_high:
        mask = probs >= t
        tail_conv_rates.append(float(y_arr[mask].mean()) if mask.sum() >= 30 else np.nan)

    low_mask = probs < t_low
    mid_mask = (probs >= t_low) & (probs < t_high)
    high_mask = probs >= t_high

    def _tier(name, rng, mask, action, rationale):
        return {
            "tier": name,
            "range": rng,
            "count": int(mask.sum()),
            "share": float(mask.mean() * 100),
            "conv": float(y_arr[mask].mean() * 100) if mask.any() else 0.0,
            "action": action,
            "rationale": rationale,
        }

    return {
        "grid_low": grid_low,
        "f1_scores": np.array(f1_scores),
        "prec_scores": np.array(prec_scores),
        "rec_scores": np.array(rec_scores),
        "grid_high": grid_high,
        "tail_conv_rates": np.array(tail_conv_rates),
        "t_low": t_low,
        "t_high": t_high,
        "best_f1": best_f1,
        "t_high_rule_met": rule_met,
        "n": int(len(y_arr)),
        "tiers": [
            _tier(
                "Tier 3 · Just Browsing",
                f"< {t_low*100:.1f}%",
                low_mask,
                "No Voucher · Normal Browsing",
                "Too few of them buy to cover coupon costs—keep them on zero-cost product pages.",
            ),
            _tier(
                "Tier 2 · On the Fence",
                f"{t_low*100:.1f}% – {t_high*100:.1f}%",
                mid_mask,
                "Send 5–10% Voucher / Chat Prompt",
                "They are undecided and price-sensitive—a small discount is enough to push them to buy.",
            ),
            _tier(
                "Tier 1 · Ready to Buy",
                f"≥ {t_high*100:.1f}%",
                high_mask,
                "No Voucher · Fast Checkout",
                "They already buy 75%+ of the time on their own—giving discounts here just wastes profit.",
            ),
        ],
    }


def render(assets: dict) -> None:
    if st.button("← Back to Live Predictor", type="secondary"):
        st.session_state["active_lab"] = None
        st.rerun()

    X_train = assets["X_train"]
    y_train = assets["y_train"]
    n_train = len(y_train)
    st.markdown(
        f"""
        <div class="hero-banner" style="padding: 22px 30px; margin-bottom: 18px;">
            <div class="hero-eyebrow">PRESCRIPTIVE ANALYTICS &amp; SENSITIVITY SIMULATION LAB</div>
            <div class="hero-title" style="font-size: 2.3rem !important;">Threshold Derivation &amp; Voucher Allocation Simulation</div>
            <div class="hero-sub" style="font-size: 1.45rem !important;">
                Separating <b>observed historical OOF conversion data</b> (<b>N = {n_train:,}</b>) from <b>counterfactual promo-lift assumptions</b>—stress-testing why targeting only Tier 2 remains robust even under conservative uplift.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pol_all = dict(assets.get("policy_thresholds", {}) or {})

    ann_path = os.path.join(MODELS_DIR, "ann_model.pkl")
    ann_clf = None
    if os.path.isfile(ann_path):
        try:
            ann_clf = safe_joblib_load(ann_path)
            if "ann_mlp" not in pol_all:
                pol_all["ann_mlp"] = compute_plugin_oof_policy(ann_clf, X_train, y_train, ann_path)
        except Exception as exc:
            ann_clf = None
            st.warning(f"ANN model skipped: {exc}")

    engines = {}
    if "svm_cal" in pol_all and "oof_probs" in pol_all["svm_cal"]:
        engines["Linear SVM (Tuned & Calibrated)"] = "svm_cal"
    if "ann_mlp" in pol_all and "oof_probs" in pol_all["ann_mlp"]:
        engines["Artificial Neural Network (Tuned MLP)"] = "ann_mlp"
    if "dt_bal" in pol_all and "oof_probs" in pol_all["dt_bal"]:
        engines["Decision Tree (Balanced)"] = "dt_bal"

    if not engines:
        st.error("No OOF threshold data found. Please check main.load_all_assets().")
        return

    engine_opt = st.radio("Select Model Calibration Source:", list(engines.keys()), horizontal=True)
    key = engines[engine_opt]
    fixed_low = pol_all[key]["t_low"] if key == "ann_mlp" else None
    res = _compute_oof_curves(pol_all[key]["oof_probs"], y_train.to_numpy(), key, fixed_t_low=fixed_low)
    n_train = res["n"]

    t_low = res["t_low"]
    t_high = res["t_high"]
    tiers = res["tiers"]
    is_ann = (key == "ann_mlp")

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        with st.container(border=True):
            st.caption("MIN VOUCHER CUTOFF · T_LOW")
            st.markdown(f"<div style='font-size:2.8rem;font-weight:800;color:{PRIMARY};'>{t_low*100:.1f}%</div>", unsafe_allow_html=True)
            st.markdown(
                f"Visitors below **{t_low*100:.1f}%** rarely buy—sending coupons here wastes budget. "
                f"(Tuned via 5-fold CV for best F1 = **{res['best_f1']:.4f}**)"
            )

    with k2:
        with st.container(border=True):
            st.caption("NO-VOUCHER CUTOFF · T_HIGH")
            st.markdown(f"<div style='font-size:2.8rem;font-weight:800;color:{ORANGE};'>{t_high*100:.1f}%</div>", unsafe_allow_html=True)
            if res.get("t_high_rule_met", True):
                st.markdown(
                    f"Visitors above **{t_high*100:.1f}%** already buy **{tiers[2]['conv']:.1f}%** of the time on their own—"
                    "giving discounts here just cuts into profit."
                )
            else:
                st.markdown(
                    f"No cutoff reaches the 75% natural-buy rule on this model, so **{t_high*100:.1f}%** acts as a fallback "
                    f"(`t_low + 15%`), where **{tiers[2]['conv']:.1f}%** buy on their own."
                )
    with k3:
        with st.container(border=True):
            st.caption("SWEET SPOT FOR VOUCHERS · TIER 2")
            st.markdown(f"<div style='font-size:2.8rem;font-weight:800;color:{INK};'>{t_low*100:.1f}% – {t_high*100:.1f}%</div>", unsafe_allow_html=True)
            st.markdown(
                f"Captures the **{tiers[1]['share']:.1f}%** of undecided shoppers (**{tiers[1]['count']:,}** sessions, "
                f"**{tiers[1]['conv']:.1f}%** base buy rate) where a small voucher actually changes their mind."
            )

    with st.container(border=True):
        st.markdown(f'<h2 class="sec-title">1. Mathematical Derivation of Decision Cutoffs (Observed 5-Fold OOF, N = {n_train:,})</h2>', unsafe_allow_html=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9))

        low_label = (
            f"ANN TunedThresholdCV t_low = {t_low*100:.1f}% (F1 = {res['best_f1']:.3f})"
            if is_ann else
            f"Optimal t_low = {t_low*100:.1f}% (F1 = {res['best_f1']:.3f})"
        )
        ax1.plot(res["grid_low"] * 100, res["f1_scores"], color=PRIMARY, lw=2.8, label="F1-Score")
        ax1.plot(res["grid_low"] * 100, res["prec_scores"], color="#3B82F6", lw=1.6, ls="--", label="Precision")
        ax1.plot(res["grid_low"] * 100, res["rec_scores"], color=MUTED, lw=1.6, ls=":", label="Recall")
        ax1.axvline(t_low * 100, color=ORANGE, lw=2.2, ls="--", label=low_label)
        ax1.set_title(
            "A. ANN Threshold Tuning via 5-Fold OOF F1" if is_ann else "A. Finding t_low via F1-Score Optimization",
            fontweight="bold",
            pad=14,
        )
        ax1.set_xlabel("Probability Threshold (%)")
        ax1.set_ylabel("Metric Score (0 to 1)")
        ax1.set_ylim(0, 1.05)
        legend_below(ax1, ncol=2, offset=-0.22)

        valid = ~np.isnan(res["tail_conv_rates"])
        ax2.plot(res["grid_high"][valid] * 100, res["tail_conv_rates"][valid] * 100, color=PRIMARY, lw=2.8, label="Cumulative Organic Conversion Rate (%)")
        ax2.axhline(75.0, color="#1E242B", lw=1.4, ls=":", label="75% Margin-Protection Target")
        ax2.axvline(t_high * 100, color=ORANGE, lw=2.2, ls="--", label=f"Derived t_high = {t_high*100:.1f}%")
        ax2.set_title("B. Finding t_high via 75% Organic Conversion Rule", fontweight="bold", pad=14)
        ax2.set_xlabel("Minimum Probability Cutoff (%)")
        ax2.set_ylabel("Observed Conversion Rate Above Cutoff (%)")
        ax2.set_ylim(35, 100)
        legend_below(ax2, ncol=1, offset=-0.22)

        render_fig(fig)
        plt.close(fig)

        st.markdown(
            f"""
            <div class="eda-note" style="margin-top: 10px;">
                <div class="eda-note-title">How {engine_opt} Sets These Two Cutoffs</div>
                <ul>
                    <li><b>Minimum Voucher Line — t_low = {t_low*100:.1f}% (Panel A):</b> We tested different probability cutoffs (using 5-fold CV) and picked <b>{t_low*100:.1f}%</b> because it gives the best F1-Score (<b>{res['best_f1']:.4f}</b>). Visitors below this line rarely buy, so we skip them to save budget.</li>
                    <li><b>Profit-Protection Ceiling — t_high = {t_high*100:.1f}% (Panel B):</b> Looking upward from <code>t_low</code>, <b>{t_high*100:.1f}%</b> is the point where visitors already buy <b>75%</b> of the time without any discount (with a minimum <code>t_low + 15%</code> gap as a safety floor). Above this line, vouchers only eat into profit.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown('<h2 class="sec-title">2. Segmented Action Matrix &amp; Counterfactual Profit Stress-Test</h2>', unsafe_allow_html=True)
        st.caption(
            "Methodological Note: Bar heights below reflect observed historical OOF conversion rates, whereas the simulator on the right "
            "models hypothetical causal uplift (Δp) to stress-test strategy robustness under conservative scenarios."
        )

        c_left, c_right = st.columns([1.15, 1.0], gap="large")
        with c_left:
            fig_bar, ax_b = plt.subplots(figsize=(6.8, 4.6))
            labels = [f"Tier 3\n(<{t_low*100:.1f}%)", f"Tier 2\n({t_low*100:.1f}–{t_high*100:.1f}%)", f"Tier 1\n(≥{t_high*100:.1f}%)"]
            convs = [tiers[0]["conv"], tiers[1]["conv"], tiers[2]["conv"]]
            shares = [tiers[0]["share"], tiers[1]["share"], tiers[2]["share"]]
            colors = [NEUTRAL_BAR, ORANGE, PRIMARY]

            bars = ax_b.bar(labels, convs, width=0.46, color=colors)
            ax_b.axhline(float(y_train.mean() * 100), color=INK, ls="--", lw=1.4, label=f"Storewide Avg ({y_train.mean()*100:.1f}%)")
            ax_b.set_title(f"Observed OOF Conversion by Tier ({engine_opt.split(' (')[0]})", fontweight="bold", pad=14)
            ax_b.set_ylabel("Observed Conversion Rate (%)")
            ax_b.set_ylim(0, 102)
            legend_below(ax_b, ncol=1, offset=-0.18)

            for bar, conv, sh in zip(bars, convs, shares):
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2,
                    conv + 2.2,
                    f"{conv:.1f}% buy\n({sh:.1f}% traffic)",
                    ha="center", va="bottom", fontsize=13.7, fontweight="bold",
                )
            render_fig(fig_bar)
            plt.close(fig_bar)

        with c_right:
            st.markdown("**Sensitivity Stress-Test Simulator (Per 1,000 Visitors)**")
            margin_val = st.slider("Average Gross Profit per Order ($)", 15, 60, 28, step=1)
            voucher_cost = st.slider("Voucher Face Value / Margin Give-up ($)", 2, 15, 6, step=1)
            lift_pct = st.slider("Assumed Causal Lift in Tier 2 (+pp) [Scenario Parameter]", 0, 25, 12, step=1)

            n_sim = 1000.0
            s3, c3 = tiers[0]["share"] / 100.0, tiers[0]["conv"] / 100.0
            s2, c2 = tiers[1]["share"] / 100.0, tiers[1]["conv"] / 100.0
            s1, c1 = tiers[2]["share"] / 100.0, tiers[2]["conv"] / 100.0

            profit_none = n_sim * (s3 * c3 + s2 * c2 + s1 * c1) * margin_val

            c2_lifted = min(c2 + lift_pct / 100.0, 0.95)
            profit_tier2 = n_sim * (
                (s3 * c3 * margin_val)
                + (s2 * c2_lifted * (margin_val - voucher_cost))
                + (s1 * c1 * margin_val)
            )

            c3_lifted = min(c3 + (lift_pct * 0.25) / 100.0, 0.95)
            c1_lifted = min(c1 + 0.02, 0.99)
            profit_blanket = n_sim * (
                (s3 * c3_lifted + s2 * c2_lifted + s1 * c1_lifted) * (margin_val - voucher_cost)
            )

            net_margin_after_voucher = max(margin_val - voucher_cost, 1e-6)
            breakeven_lift_pp = (c2 * voucher_cost / net_margin_after_voucher) * 100.0

            delta_vs_none = profit_tier2 - profit_none
            delta_vs_blanket = profit_tier2 - profit_blanket

            m_col1, m_col2 = st.columns(2, gap="medium")
            with m_col1:
                st.metric("Targeted Tier-2 Net Profit", f"${profit_tier2:,.0f}", f"{_money(delta_vs_none)} vs. No Promo")
            with m_col2:
                st.metric("Advantage vs. Blanket Promo", _money(delta_vs_blanket), f"Break-even lift: +{breakeven_lift_pp:.1f} pp")

            if lift_pct >= breakeven_lift_pp:
                st.success(
                    f"**Stress-Test Passed (Assumed +{lift_pct} pp ≥ Break-Even +{breakeven_lift_pp:.1f} pp):** "
                    f"Even at this assumed uplift, isolating spend on Tier 2 beats both "
                    f"no-promo (**{_money(delta_vs_none)}**) and blanket discounting (**{_money(delta_vs_blanket)}**)."
                )
            else:
                st.warning(
                    f"**Below Break-Even Threshold (+{lift_pct} pp < +{breakeven_lift_pp:.1f} pp):** "
                    f"At this ultra-low uplift, coupon margin give-up exceeds incremental volume—demonstrating why "
                    f"validating real uplift via A/B testing is essential before scaling."
                )

        st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)
        policy_df = pd.DataFrame([
            {
                "Customer Group": t["tier"],
                "Buy Probability": t["range"],
                "Traffic Share": f"{t['share']:.1f}%",
                "Actual Buy Rate": f"{t['conv']:.1f}%",
                "What To Do": t["action"],
                "Why It Makes Sense": t["rationale"],
            }
            for t in reversed(tiers)
        ])
        render_table(policy_df, right_cols=["Traffic Share", "Actual Buy Rate"])

    with st.container(border=True):
        st.markdown('<h2 class="sec-title">3. Next Step: Testing Real Voucher Impact (A/B Test Plan)</h2>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="eda-note" style="margin-top: 4px;">
                <div class="eda-note-title">Why We Use an Assumption Now — And How We Measure Real Results Later</div>
                <ul>
                    <li><b>Why +{lift_pct}% Is Only an Estimate:</b> Our dataset tracks browsing behavior, not past coupon campaigns. That means our model predicts who is likely to buy on their own, while the <b>+{lift_pct}%</b> lift above is a simulation slider rather than a measured coupon effect.</li>
                    <li><b>2-Week 50/50 Test on Tier 2 Only:</b> When deployed live, only undecided visitors in <b>Tier 2 ({t_low*100:.1f}% – {t_high*100:.1f}%)</b> enter a 2-week split test: half receive the <b>${voucher_cost}</b> voucher or chat prompt (<b>Treatment</b>), and half see the normal checkout with no promo (<b>Control</b>).</li>
                    <li><b>Updating the Simulator with Real Data:</b> Comparing both groups gives the true conversion boost (<i>ΔCR = Treatment − Control</i>). We plug that real number back in to replace the slider assumption.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )