from scipy.stats import chi2_contingency, norm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from main import (
    CRIMSON_HIGHLIGHT,
    INK,
    MONTH_LIST,
    ORANGE,
    PERIWINKLE,
    PRIMARY,
    PRIMARY_DARK,
    PURPLE,
    legend_below,
    render_fig,
    render_table,
)


def wilson_ci(successes: np.ndarray, totals: np.ndarray, z: float = 1.96):
    totals_safe = np.where(totals == 0, 1, totals)
    p_hat = successes / totals_safe
    denom = 1 + (z**2) / totals_safe
    center = (p_hat + (z**2) / (2 * totals_safe)) / denom
    half_width = (z * np.sqrt((p_hat * (1 - p_hat) + (z**2) / (4 * totals_safe)) / totals_safe)) / denom
    return np.clip(center - half_width, 0.0, 1.0), np.clip(center + half_width, 0.0, 1.0)


@st.cache_data(show_spinner=False)
def bootstrap_cramers_v(cat_series: pd.Series, target_series: pd.Series, n_boot: int = 400, seed: int = 42):
    rng = np.random.default_rng(seed)
    x_codes, uniques = pd.factorize(cat_series, sort=False)
    y_codes = target_series.to_numpy(dtype=np.int64)
    k = len(uniques)
    n = len(y_codes)
    if k < 2 or n == 0:
        return 0.0, 0.0

    v_samples = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        flat = x_codes[idx] * 2 + y_codes[idx]
        ct = np.bincount(flat, minlength=k * 2).reshape(k, 2)
        row_sums = ct.sum(axis=1)
        col_sums = ct.sum(axis=0)
        valid = row_sums > 0
        if valid.sum() < 2 or (col_sums > 0).sum() < 2:
            v_samples[b] = 0.0
            continue
        ct_v = ct[valid]
        rs = row_sums[valid][:, None]
        expected = rs * col_sums[None, :] / n
        chi2 = float(((ct_v - expected) ** 2 / expected).sum())
        v_samples[b] = np.sqrt(chi2 / n)

    return float(np.percentile(v_samples, 2.5)), float(np.percentile(v_samples, 97.5))


def _two_proportion_comparison(x_new: int, n_new: int, x_ret: int, n_ret: int):
    if min(n_new, n_ret) <= 0 or min(x_new, x_ret, n_new - x_new, n_ret - x_ret) <= 0:
        return None
    p_new = x_new / n_new
    p_ret = x_ret / n_ret
    diff = p_new - p_ret

    se_unpooled = np.sqrt(p_new * (1 - p_new) / n_new + p_ret * (1 - p_ret) / n_ret)
    ci_diff_lo, ci_diff_hi = diff - 1.96 * se_unpooled, diff + 1.96 * se_unpooled

    p_pool = (x_new + x_ret) / (n_new + n_ret)
    z_stat = diff / np.sqrt(p_pool * (1 - p_pool) * (1 / n_new + 1 / n_ret))
    p_val_z = 2 * (1 - norm.cdf(abs(z_stat)))

    a, b = x_new, n_new - x_new
    c, d = x_ret, n_ret - x_ret
    odds_ratio = (a * d) / (b * c)
    se_log_or = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    or_lo = float(np.exp(np.log(odds_ratio) - 1.96 * se_log_or))
    or_hi = float(np.exp(np.log(odds_ratio) + 1.96 * se_log_or))

    return {
        "diff_pp": diff * 100,
        "ci_lo_pp": ci_diff_lo * 100,
        "ci_hi_pp": ci_diff_hi * 100,
        "z_stat": float(z_stat),
        "p_val_z": float(p_val_z),
        "odds_ratio": float(odds_ratio),
        "or_lo": or_lo,
        "or_hi": or_hi,
    }


def _render_verdict_banner(p_val: float, cramers_v: float, label: str, n_total: int = 0) -> None:
    if p_val < 0.05 and cramers_v >= 0.10:
        bg, border, accent, tag, desc = (
            "linear-gradient(135deg, #F2FAF6 0%, #E5F5ED 100%)",
            "#B7DEC9",
            PRIMARY_DARK,
            "MEANINGFUL DIFFERENCE (Reject H₀ · Moderate+ Effect)",
            f"<b>{label}</b> shows both statistical significance (p &lt; 0.05) and a practical gap worth acting on (Cramér's V = {cramers_v:.4f}).",
        )
    elif p_val < 0.05:
        bg, border, accent, tag, desc = (
            "linear-gradient(135deg, #FFFDF5 0%, #FEF6DC 100%)",
            "#F6D98E",
            "#B45309",
            "STATISTICALLY SIGNIFICANT, TINY REAL-WORLD GAP (V < 0.10)",
            f"Because N = {n_total:,} is large, <b>{label}</b> passes p &lt; 0.05, but Cramér's V ({cramers_v:.4f}) shows the actual conversion difference is very small.",
        )
    else:
        bg, border, accent, tag, desc = (
            "linear-gradient(135deg, #F8FAFC 0%, #F1F5F9 100%)",
            "#CBD5E1",
            "#475569",
            "NO SIGNIFICANT DIFFERENCE (Fail to Reject H₀)",
            f"Conversion rates across <b>{label}</b> groups are statistically indistinguishable from random noise (p = {p_val:.4f} ≥ 0.05).",
        )

    st.markdown(
        f"""
        <div style="background:{bg}; border:1px solid {border}; border-left:6px solid {accent};
                    border-radius:16px; padding:32px 40px; margin:18px 0 30px 0;
                    box-shadow:0 2px 10px rgba(22,48,42,0.04);">
            <div style="font-size:1.35rem; font-weight:800; letter-spacing:0.03em; color:{accent}; margin-bottom:14px;">
                {tag}
            </div>
            <div style="font-size:1.65rem; color:{INK}; line-height:1.95;">
                {desc}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_unified_conclusion(title_headline: str, bullets: list[str], stats_line: str) -> None:
    bullets_html = "".join(f"<li style='margin-bottom:14px;'>{b}</li>" for b in bullets)
    st.markdown(
        f"""
        <div style="background:#FFFFFF; border:1px solid #CBD5E1; border-left:5px solid {PRIMARY};
                    border-radius:16px; padding:30px 36px; margin-top:26px; box-shadow:0 1px 3px rgba(0,0,0,0.03);">
            <div style="font-size:1.65rem; font-weight:800; color:#0F172A; margin-bottom:18px;">
                Conclusion — {title_headline}
            </div>
            <ul style="margin:0 0 20px 0; padding-left:28px; font-size:1.5rem; color:#1E293B; line-height:1.95;">
                {bullets_html}
            </ul>
            <div style="border-top:1px dashed #CBD5E1; padding-top:18px; font-size:1.3rem; color:#475569; line-height:1.85;">
                <b>Statistical Evidence:</b> {stats_line}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_selector_cards(cards: list[dict], state_key: str, key_prefix: str) -> str:
    selected_val = st.session_state[state_key]
    cols = st.columns(len(cards), gap="medium")

    for col, card in zip(cols, cards):
        is_active = card["value"] == selected_val
        accent = card["accent"]
        arrow_char = "↗" if is_active else "↓"
        border_css = f"2px solid {accent}" if is_active else "1px solid #E2E8F0"
        shadow_css = "0 6px 16px rgba(15, 23, 42, 0.08)" if is_active else "0 1px 3px rgba(15, 23, 42, 0.03)"
        footer_text = "Currently viewing ✓" if is_active else card["cta"]

        with col:
            st.markdown(
                f"""
                <div style="background:#FFFFFF; border:{border_css}; border-top:4px solid {accent};
                            border-radius:12px; padding:26px 28px 24px 28px;
                            box-shadow:{shadow_css}; margin-bottom:16px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;
                                font-size:1.3rem; font-weight:700; color:#475569; margin-bottom:16px;">
                        <span>{card['title']}</span>
                        <span style="font-size:1.4rem; color:{accent if is_active else '#64748B'};">{arrow_char}</span>
                    </div>
                    <div style="font-size:2.05rem; font-weight:800; color:{PRIMARY_DARK}; line-height:1.2; margin-bottom:12px;">
                        {card['big_val']}
                    </div>
                    <div style="font-size:1.25rem; color:#475569; line-height:1.7; min-height:3.6em; margin-bottom:18px;">
                        {card['subtitle']}
                    </div>
                    <div style="font-size:1.3rem; font-weight:700; color:{accent};">
                        {footer_text}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                "Selected" if is_active else f"Inspect {card['short_btn']} →",
                key=f"{key_prefix}_{card['value']}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if not is_active:
                    st.session_state[state_key] = card["value"]
                    st.rerun()

    return st.session_state[state_key]


def render(assets: dict) -> None:
    raw_df = assets["raw_df"]
    overall_avg = raw_df["Revenue_Int"].mean() * 100

    st.markdown('<h2 class="sec-title">Statistical Inference &amp; Hypothesis Testing</h2>', unsafe_allow_html=True)
    st.caption(
        f"Chi-Square independence & two-proportion Z tests across N = {len(raw_df):,} sessions (α = 0.05, storewide baseline = {overall_avg:.2f}%)."
    )

    st.markdown(
        """
        <div style="height: 22px;"></div>
        <style>
        div[data-testid="stTabs"] [role="tablist"] {
            width: 100% !important;
            margin-bottom: 30px !important;
        }
        div[data-testid="stTabs"] [role="tab"]:nth-of-type(1),
        div[data-testid="stTabs"] [role="tab"]:nth-of-type(3) {
            padding: 16px 32px !important;
            font-size: 1.65rem !important;
            font-weight: 700 !important;
        }
        div[data-testid="stTabs"] [role="tab"]:nth-of-type(2) {
            flex-grow: 1 !important;
            min-width: 120px !important;
            opacity: 0 !important;
            visibility: hidden !important;
            pointer-events: none !important;
            cursor: default !important;
            user-select: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    tab_temporal, tab_spacer, tab_tech = st.tabs([
        "1. Visitor & Calendar Events",
        " ",
        "2. Tech & Regional Environment",
    ])

    with tab_spacer:
        pass

    with tab_temporal:
        if "hyp_temp_choice" not in st.session_state:
            st.session_state["hyp_temp_choice"] = "VisitorType"

        def _rate(mask) -> float:
            sub = raw_df.loc[mask, "Revenue_Int"]
            return float(sub.mean() * 100) if len(sub) else 0.0

        n_all = len(raw_df)
        r_new = _rate(raw_df["VisitorType"] == "New_Visitor")
        r_ret = _rate(raw_df["VisitorType"] == "Returning_Visitor")
        r_norm = _rate(raw_df["SpecialDay"] == 0)
        r_spec = _rate(raw_df["SpecialDay"] > 0)
        r_wke = _rate(raw_df["Weekend"].astype(bool))
        r_wkd = _rate(~raw_df["Weekend"].astype(bool))
        mon = raw_df.groupby("Month")["Revenue_Int"].agg(["size", "mean"])
        mon["mean"] = mon["mean"] * 100
        top_traffic = mon["size"].idxmax()
        top_conv = mon["mean"].idxmax()
        dec_rate = float(mon["mean"].get("Dec", np.nan))
        sd_diff = r_spec - r_norm

        ct_vis_pre = pd.crosstab(raw_df["VisitorType"], raw_df["Revenue_Int"]).reindex(columns=[0, 1], fill_value=0)
        vis_comp = None
        if {"New_Visitor", "Returning_Visitor"} <= set(ct_vis_pre.index):
            vis_comp = _two_proportion_comparison(
                int(ct_vis_pre.loc["New_Visitor", 1]),
                int(ct_vis_pre.loc["New_Visitor"].sum()),
                int(ct_vis_pre.loc["Returning_Visitor", 1]),
                int(ct_vis_pre.loc["Returning_Visitor"].sum()),
            )
        ret_share = float((raw_df["VisitorType"] == "Returning_Visitor").mean() * 100)
        n_other = int((raw_df["VisitorType"] == "Other").sum())

        temp_cards = [
            {
                "value": "VisitorType",
                "title": "Visitor Type",
                "short_btn": "Visitor Type",
                "big_val": f"{r_new:.1f}% vs {r_ret:.1f}%",
                "subtitle": (f"New vs. Returning visitors ({vis_comp['odds_ratio']:.2f}× buyer odds)" if vis_comp else "New vs. Returning visitors"),
                "cta": "Open visitor segment test ↓",
                "accent": PRIMARY,
            },
            {
                "value": "SpecialDay_Group",
                "title": "Special Day Proximity",
                "short_btn": "Special Day",
                "big_val": f"{r_spec:.1f}% vs {r_norm:.1f}%",
                "subtitle": "Holiday window vs. normal shopping days",
                "cta": "Open holiday proximity test ↓",
                "accent": ORANGE,
            },
            {
                "value": "Weekend_Group",
                "title": "Day of Week",
                "short_btn": "Weekend",
                "big_val": f"{r_wke:.1f}% vs {r_wkd:.1f}%",
                "subtitle": "Weekend vs. weekday session conversion",
                "cta": "Open weekday/weekend test ↓",
                "accent": PURPLE,
            },
            {
                "value": "Month",
                "title": "Peak Seasonality",
                "short_btn": "Seasonality",
                "big_val": f"{top_conv} ({mon.loc[top_conv, 'mean']:.1f}%)",
                "subtitle": f"Highest conversion vs. {top_traffic} traffic peak",
                "cta": "Open monthly seasonality test ↓",
                "accent": PERIWINKLE,
            },
        ]

        temp_choice = _render_selector_cards(temp_cards, "hyp_temp_choice", "temp_card")

        temp_meta = {
            "VisitorType": {
                "name": "Visitor Type",
                "hypothesis": "H₀: New Visitors, Returning Visitors, and Other visitors all convert at the exact same rate.",
                "headline": (
                    f"First-Time Visitors Convert at {vis_comp['odds_ratio']:.1f}× the Odds of Returning Visitors" if vis_comp and vis_comp["odds_ratio"] >= 1
                    else "New and Returning Visitors Convert Differently" if vis_comp is None
                    else f"First-Time Visitors Convert at Only {vis_comp['odds_ratio']:.2f}× the Odds of Returning Visitors"
                ),
                "bullets": [
                    f"<b>What happens:</b> <b>New Visitors</b> buy at <b>{r_new:.2f}%</b> vs. <b>{r_ret:.2f}%</b> for <b>Returning Visitors</b> ({(vis_comp['diff_pp'] if vis_comp else r_new - r_ret):+.2f} percentage points" + (f"; {vis_comp['odds_ratio']:.2f}× the odds)." if vis_comp else ")."),
                    f"<b>Possible reason (hypothesis, not proven by this data):</b> Returning visitors make up <b>{ret_share:.0f}%</b> of traffic and may browse repeatedly to compare prices, whereas new visitors may arrive with a more specific buying goal. This dataset has no acquisition-channel field, so this explanation needs separate testing.",
                    "<b>Takeaway:</b> Treat New Visitors with high predicted probability as likely buyers who may not need a discount, and test gentle nudges (e.g. cart reminders) on hesitant Returning Visitors.",
                ],
            },
            "SpecialDay_Group": {
                "name": "Special Day Proximity",
                "hypothesis": "H₀: Shopping close to a major holiday (e.g., Valentine's Day, Mother's Day) does not change conversion rate.",
                "headline": "Holiday Windows Bring Browsers, Not Instant Buyers" if sd_diff < 0 else "Holiday Windows Lift Conversion",
                "bullets": [
                    f"<b>What happens:</b> Conversion {'drops' if sd_diff < 0 else 'rises'} from <b>{r_norm:.2f}%</b> on <b>Normal Days</b> to <b>{r_spec:.2f}%</b> <b>Near Special Days</b> ({sd_diff:+.2f} percentage points).",
                    "<b>Possible reason (hypothesis):</b> shoppers may compare deals and build wishlists in holiday weeks rather than check out immediately; the data shows the gap, not the cause.",
                    "<b>Takeaway:</b> Test promo timing around the holiday window (warm-ups and follow-ups) rather than assuming peak days respond best.",
                ],
            },
            "Weekend_Group": {
                "name": "Weekend vs. Weekday",
                "hypothesis": "H₀: Weekend and Weekday visitors convert at the exact same rate.",
                "headline": "Weekend vs. Weekday Conversion",
                "bullets": [
                    f"<b>What happens:</b> Weekends convert at <b>{r_wke:.2f}%</b> compared to <b>{r_wkd:.2f}%</b> on weekdays ({r_wke - r_wkd:+.2f} percentage points).",
                    f"<b>How to read it:</b> With N = {n_all:,} sessions, even a small gap can reach p &lt; 0.05. Check the verdict banner above: it compares significance with the effect size (Cramér's V) so you can see whether the gap matters in practice.",
                    "<b>Takeaway:</b> Unless the banner reports a meaningful effect, keep checkout assistance uniform across all 7 days.",
                ],
            },
            "Month": {
                "name": "Monthly Seasonality",
                "hypothesis": f"H₀: Purchase conversion stays flat at ~{overall_avg:.2f}% across all {len(mon)} active months.",
                "headline": f"{top_traffic} Draws the Biggest Crowd, {top_conv} Delivers the Highest Conversion",
                "bullets": [
                    f"<b>What happens:</b> <b>{top_traffic}</b> brings the most sessions ({int(mon.loc[top_traffic, 'size']):,}) yet converts at only <b>{mon.loc[top_traffic, 'mean']:.1f}%</b>, while <b>{top_conv}</b> peaks at <b>{mon.loc[top_conv, 'mean']:.1f}%</b>"
                    + (f" before cooling to <b>{dec_rate:.1f}%</b> in <b>December</b>." if not np.isnan(dec_rate) and top_conv != "Dec" else "."),
                    "<b>Possible reason (hypothesis):</b> high-traffic months can attract more casual browsing, while months with seasonal sales may attract buyers with firmer intent; this data cannot confirm the cause.",
                    f"<b>Takeaway:</b> Concentrate campaign spend in high-converting months like <b>{top_conv}</b> rather than chasing raw traffic volume in <b>{top_traffic}</b>.",
                ],
            },
        }[temp_choice]

        st.markdown(
            f"""
            <div style="background:#FFFFFF; border:1px solid #DCE6E1; border-left:6px solid #64748B;
                        border-radius:16px; padding:28px 34px; margin:22px 0 18px 0;
                        box-shadow:0 2px 8px rgba(22,48,42,0.04);">
                <span style="display:inline-block; background:#F1F5F9; color:#334155; font-size:1.15rem;
                             font-weight:800; letter-spacing:0.06em; text-transform:uppercase;
                             padding:4px 12px; border-radius:6px; margin-bottom:14px;">
                    Null Hypothesis · {temp_meta["name"]}
                </span>
                <div style="font-size:1.55rem; color:{INK}; line-height:1.95; font-weight:500;">
                    {temp_meta["hypothesis"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ct_t = pd.crosstab(raw_df[temp_choice], raw_df["Revenue_Int"])[[0, 1]]
        if temp_choice == "Month":
            ct_t = ct_t.reindex(MONTH_LIST)
        elif temp_choice == "VisitorType":
            ct_t = ct_t.reindex([v for v in ["New_Visitor", "Returning_Visitor", "Other"] if v in ct_t.index])

        chi2_t, p_val_t, dof_t, expected_t = chi2_contingency(ct_t)
        n_t = int(ct_t.values.sum())
        v_t = float(np.sqrt(chi2_t / (n_t * (min(ct_t.shape) - 1))))
        ci_v_lo, ci_v_hi = bootstrap_cramers_v(raw_df[temp_choice], raw_df["Revenue_Int"])

        _render_verdict_banner(p_val_t, v_t, temp_meta["name"], n_t)

        with st.container(border=True):
            if temp_choice == "VisitorType" and vis_comp is not None:
                c1, c2, c3, c4 = st.columns(4, gap="medium")
                c1.metric("Omnibus Chi-Square (χ²)", f"{chi2_t:.2f}", delta=f"df = {dof_t} | Min Exp = {expected_t.min():.1f}", delta_color="off")
                c2.metric("Two-Proportion Z (New vs Ret)", f"Z = {vis_comp['z_stat']:.2f}", delta=f"p = {vis_comp['p_val_z']:.4e}", delta_color="off")
                c3.metric("New − Returning Lift", f"{vis_comp['diff_pp']:+.2f} pp", delta=f"95% CI: [{vis_comp['ci_lo_pp']:+.2f}, {vis_comp['ci_hi_pp']:+.2f}] pp", delta_color="off")
                c4.metric("Odds Ratio (New / Ret)", f"{vis_comp['odds_ratio']:.2f}×", delta=f"95% CI: [{vis_comp['or_lo']:.2f}, {vis_comp['or_hi']:.2f}]", delta_color="off")
            else:
                c1, c2, c3 = st.columns(3, gap="medium")
                c1.metric("Chi-Square (χ²)", f"{chi2_t:.2f}", delta=f"df = {dof_t}", delta_color="off")
                c2.metric("p-value (Significance)", f"{p_val_t:.4e}", delta="Significant (< 0.05)" if p_val_t < 0.05 else "Not Significant", delta_color="off")
                c3.metric("Cramér's V (Effect Size)", f"{v_t:.4f}", delta=f"95% CI: [{ci_v_lo:.4f}, {ci_v_hi:.4f}]", delta_color="off")

        tot_t = ct_t.sum(axis=1).to_numpy()
        buy_t = ct_t[1].to_numpy()
        non_buy_t = ct_t[0].to_numpy()
        exp_buy_t = expected_t[:, 1]
        share_t = (tot_t / tot_t.sum()) * 100
        rate_t = (buy_t / tot_t) * 100
        w_lo, w_hi = wilson_ci(buy_t, tot_t)

        if temp_choice == "SpecialDay_Group":
            df_temp_clean = pd.DataFrame({
                "Category": ct_t.index.astype(str),
                "Sessions (n)": [f"{x:,}" for x in tot_t],
                "Traffic Share": [f"{s:.1f}%" for s in share_t],
                "Non-Buyers": [f"{x:,}" for x in non_buy_t],
                "Buyers": [f"{x:,}" for x in buy_t],
                "Expected Buyers (H₀)": [f"{e:,.1f}" for e in exp_buy_t],
                "Conversion Rate": [f"{r:.2f}%" for r in rate_t],
                "Wilson 95% CI": [f"[{lo*100:.2f}%, {hi*100:.2f}%]" for lo, hi in zip(w_lo, w_hi)],
            })
            right_align_cols = ["Sessions (n)", "Traffic Share", "Non-Buyers", "Buyers", "Expected Buyers (H₀)", "Conversion Rate", "Wilson 95% CI"]
        else:
            df_temp_clean = pd.DataFrame({
                "Category": ct_t.index.astype(str),
                "Sessions (n)": [f"{x:,}" for x in tot_t],
                "Traffic Share": [f"{s:.1f}%" for s in share_t],
                "Non-Buyers": [f"{x:,}" for x in non_buy_t],
                "Buyers": [f"{x:,}" for x in buy_t],
                "Conversion Rate": [f"{r:.2f}%" for r in rate_t],
                "Wilson 95% CI": [f"[{lo*100:.2f}%, {hi*100:.2f}%]" for lo, hi in zip(w_lo, w_hi)],
            })
            right_align_cols = ["Sessions (n)", "Traffic Share", "Non-Buyers", "Buyers", "Conversion Rate", "Wilson 95% CI"]

        with st.container(border=True):
            st.markdown(f"**Complete Conversion Breakdown (`{temp_meta['name']}`)**")
            render_table(
                df_temp_clean,
                right_cols=right_align_cols,
            )

        with st.container(border=True):
            st.markdown("**Conversion Rate vs. Storewide Average (with 95% Confidence Intervals)**")
            fig_t, ax_t = plt.subplots(figsize=(11.2, 4.3))
            x_t = np.arange(len(tot_t))
            err_lo_t = np.clip(rate_t - (w_lo * 100), 0, None)
            err_hi_t = np.clip((w_hi * 100) - rate_t, 0, None)

            if temp_choice == "Month":
                ax_t.errorbar(
                    ct_t.index.astype(str), rate_t, yerr=[err_lo_t, err_hi_t],
                    fmt="o-", color=PRIMARY, ecolor="#8CBFA9", elinewidth=2.2, capsize=5, linewidth=2.6, markersize=7.5,
                    label="Monthly Rate ± 95% CI",
                )
                peak_idx = int(np.argmax(rate_t))
                ax_t.scatter([peak_idx], [rate_t[peak_idx]], color=PRIMARY_DARK, s=120, zorder=5)
                ax_t.annotate(
                    f"Peak: {rate_t[peak_idx]:.1f}%",
                    xy=(peak_idx, rate_t[peak_idx]),
                    xytext=(0, 14),
                    textcoords="offset points",
                    ha="center",
                    fontsize=12,
                    fontweight="bold",
                    color=PRIMARY_DARK,
                )
                y_upper = max((w_hi * 100).max() + 6.0, 26)
            else:
                best_bar = int(np.argmax(rate_t))
                bar_cols = [PRIMARY_DARK if i == best_bar else PERIWINKLE for i in range(len(rate_t))]
                if temp_choice == "VisitorType":
                    x_labels = ["New Visitor", "Returning Visitor", f"Other (n={n_other})"]
                else:
                    x_labels = ct_t.index.astype(str)

                bars_t = ax_t.bar(x_t, rate_t, yerr=[err_lo_t, err_hi_t], capsize=6, color=bar_cols, width=0.36)
                ax_t.set_xticks(x_t)
                ax_t.set_xticklabels(x_labels)
                for bar, r_val, hi_val in zip(bars_t, rate_t, err_hi_t):
                    ax_t.text(
                        bar.get_x() + bar.get_width() / 2, r_val + hi_val + 0.6,
                        f"{r_val:.2f}%", ha="center", va="bottom", fontsize=13, fontweight="bold",
                    )
                y_upper = max((w_hi * 100).max() + 5.5, 25)

            ax_t.axhline(overall_avg, color=CRIMSON_HIGHLIGHT, linestyle="--", linewidth=1.8, label=f"Storewide Avg ({overall_avg:.2f}%)")
            ax_t.set_ylabel("Conversion Rate (%)")
            ax_t.set_ylim(0, y_upper)
            legend_below(ax_t, ncol=2, offset=-0.16)
            render_fig(fig_t)
            plt.close(fig_t)

        if temp_choice == "VisitorType" and vis_comp is not None:
            stats_summary = (
                f"Omnibus χ² = {chi2_t:.2f} (df = {dof_t}, p = {p_val_t:.4e} &lt; 0.05), Cramér's V = {v_t:.4f} (95% CI: [{ci_v_lo:.4f}, {ci_v_hi:.4f}]); "
                f"Two-proportion Z = {vis_comp['z_stat']:.2f} (p = {vis_comp['p_val_z']:.4e}), Odds Ratio = {vis_comp['odds_ratio']:.2f} (95% CI: [{vis_comp['or_lo']:.2f}, {vis_comp['or_hi']:.2f}])."
            )
        else:
            decision_word = "Reject H₀" if p_val_t < 0.05 else "Fail to reject H₀"
            stats_summary = (
                f"{decision_word} at α = 0.05 (N = {n_t:,}): χ² = {chi2_t:.2f}, df = {dof_t}, p = {p_val_t:.4e}, "
                f"Cramér's V = {v_t:.4f} (95% CI: [{ci_v_lo:.4f}, {ci_v_hi:.4f}])."
            )

        _render_unified_conclusion(temp_meta["headline"], temp_meta["bullets"], stats_summary)

    with tab_tech:
        if "hyp_tech_choice" not in st.session_state:
            st.session_state["hyp_tech_choice"] = "OperatingSystems"

        tech_cards = [
            {
                "value": "OperatingSystems",
                "title": "Operating System",
                "short_btn": "OS",
                "big_val": f"{raw_df['OperatingSystems'].nunique()} Codes",
                "subtitle": f"Device OS groups across all {len(raw_df):,} sessions",
                "cta": "Open OS independence test ↓",
                "accent": PRIMARY,
            },
            {
                "value": "Browser",
                "title": "Web Browser",
                "short_btn": "Browser",
                "big_val": f"{raw_df['Browser'].nunique()} Codes",
                "subtitle": "Browser engines used by store visitors",
                "cta": "Open browser independence test ↓",
                "accent": ORANGE,
            },
            {
                "value": "Region",
                "title": "Geographic Region",
                "short_btn": "Region",
                "big_val": f"{raw_df['Region'].nunique()} Codes",
                "subtitle": "Anonymized visitor geographic regions",
                "cta": "Open region independence test ↓",
                "accent": PURPLE,
            },
        ]

        selected_feature = _render_selector_cards(tech_cards, "hyp_tech_choice", "tech_card")

        pool_rare = st.checkbox("Pool rare categories (< 50 sessions)", value=False)

        feature_labels = {
            "OperatingSystems": "Operating System",
            "Browser": "Web Browser",
            "Region": "Geographic Region",
        }
        readable_name = feature_labels[selected_feature]

        working_series = raw_df[selected_feature].astype(str)
        if pool_rare:
            counts = working_series.value_counts()
            rare_vals = counts[counts < 50].index.tolist()
            if rare_vals:
                working_series = working_series.apply(lambda v: "Other (<50)" if v in rare_vals else v)

        st.markdown(
            f"""
            <div style="background:#FFFFFF; border:1px solid #DCE6E1; border-left:6px solid #64748B;
                        border-radius:16px; padding:28px 34px; margin:22px 0 18px 0;
                        box-shadow:0 2px 8px rgba(22,48,42,0.04);">
                <span style="display:inline-block; background:#F1F5F9; color:#334155; font-size:1.15rem;
                             font-weight:800; letter-spacing:0.06em; text-transform:uppercase;
                             padding:4px 12px; border-radius:6px; margin-bottom:14px;">
                    Null Hypothesis · {readable_name}
                </span>
                <div style="font-size:1.55rem; color:{INK}; line-height:1.95; font-weight:500;">
                    H₀: Conversion rate is completely independent of a visitor's
                    <code style="background:#E4F2EB; color:{PRIMARY_DARK}; padding:2px 8px; border-radius:6px; font-size:0.88em; font-weight:700;">{selected_feature}</code>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ct = pd.crosstab(working_series, raw_df["Revenue_Int"])
        for c_val in [0, 1]:
            if c_val not in ct.columns:
                ct[c_val] = 0
        ct = ct[[0, 1]]
        ct = ct.loc[sorted(ct.index, key=lambda x: (x == "Other (<50)", int(x) if x.isdigit() else 999))]

        chi2, p_val, dof, _ = chi2_contingency(ct)
        n_tot = int(ct.values.sum())
        min_k = min(ct.shape)
        cramers_v = float(np.sqrt(chi2 / (n_tot * (min_k - 1)))) if min_k > 1 and n_tot > 0 else 0.0
        ci_low, ci_high = bootstrap_cramers_v(working_series, raw_df["Revenue_Int"])

        _render_verdict_banner(p_val, cramers_v, readable_name, n_tot)

        with st.container(border=True):
            m1, m2, m3 = st.columns(3, gap="medium")
            m1.metric("Chi-Square (χ²)", f"{chi2:.2f}", delta=f"df = {dof}", delta_color="off")
            m2.metric("p-value (Significance)", f"{p_val:.4e}", delta="Significant (< 0.05)" if p_val < 0.05 else "Not Significant", delta_color="off")
            m3.metric("Cramér's V (Effect Size)", f"{cramers_v:.4f}", delta=f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]", delta_color="off")

        totals = ct.sum(axis=1).to_numpy()
        buys = ct[1].to_numpy()
        non_buys = ct[0].to_numpy()
        shares = (totals / totals.sum()) * 100
        conv_rates = (buys / totals) * 100
        ci_l, ci_u = wilson_ci(buys, totals)

        summary_df = pd.DataFrame({
            f"{selected_feature} Code": ct.index.astype(str),
            "Sessions (n)": [f"{x:,}" for x in totals],
            "Traffic Share": [f"{s:.1f}%" for s in shares],
            "Non-Buyers": [f"{x:,}" for x in non_buys],
            "Buyers": [f"{x:,}" for x in buys],
            "Conversion Rate": [f"{r:.2f}%" for r in conv_rates],
            "Wilson 95% CI": [f"[{lo*100:.2f}%, {hi*100:.2f}%]" for lo, hi in zip(ci_l, ci_u)],
        })

        with st.container(border=True):
            st.markdown(f"**Complete Conversion Breakdown (`{selected_feature}`)**")
            render_table(
                summary_df,
                right_cols=["Sessions (n)", "Traffic Share", "Non-Buyers", "Buyers", "Conversion Rate", "Wilson 95% CI"],
            )

        with st.container(border=True):
            st.markdown("**Conversion Rate vs. Storewide Average (with 95% Confidence Intervals)**")
            fig_h, ax_h = plt.subplots(figsize=(11.2, 4.3))
            x_pos = np.arange(len(totals))
            yerr_low = np.clip(conv_rates - (ci_l * 100), 0, None)
            yerr_high = np.clip((ci_u * 100) - conv_rates, 0, None)

            valid_mask = totals >= 50
            if valid_mask.any():
                masked_rates = np.where(valid_mask, conv_rates, -1.0)
                top_code_idx = int(np.argmax(masked_rates))
                tech_cols = [PRIMARY_DARK if i == top_code_idx else PRIMARY for i in range(len(totals))]
            else:
                tech_cols = [PRIMARY] * len(totals)

            bars_h = ax_h.bar(x_pos, conv_rates, color=tech_cols, width=0.48)
            ax_h.errorbar(x_pos, conv_rates, yerr=[yerr_low, yerr_high], fmt="none", ecolor=INK, elinewidth=1.6, capsize=5, label="95% CI")
            for bar, r_val, hi_val in zip(bars_h, conv_rates, yerr_high):
                ax_h.text(
                    bar.get_x() + bar.get_width() / 2, r_val + hi_val + 0.6,
                    f"{r_val:.1f}%", ha="center", va="bottom", fontsize=11.5, fontweight="bold",
                )

            ax_h.axhline(overall_avg, color=ORANGE, linestyle="--", linewidth=1.8, label=f"Storewide Avg ({overall_avg:.2f}%)")
            ax_h.set_xticks(x_pos)
            ax_h.set_xticklabels(ct.index.astype(str))
            ax_h.set_ylabel("Conversion Rate (%)")
            ax_h.set_xlabel(f"{selected_feature} Code")
            ax_h.set_ylim(0, max((ci_u * 100).max() + 6.5, 26))
            legend_below(ax_h, ncol=2, offset=-0.18)
            render_fig(fig_h)
            plt.close(fig_h)

        decision_tech = "Reject H₀" if p_val < 0.05 else "Fail to reject H₀"
        tech_stats_line = (
            f"{decision_tech} at α = 0.05 (N = {n_tot:,}): χ² = {chi2:.2f}, df = {dof}, p = {p_val:.4e}, "
            f"Cramér's V = {cramers_v:.4f} (95% CI: [{ci_low:.4f}, {ci_high:.4f}])."
        )
        weak = cramers_v < 0.10
        _render_unified_conclusion(
            f"{readable_name} Has Almost No Practical Effect on Buying" if weak else f"{readable_name} Shows a Measurable Link to Buying",
            [
                f"<b>What happens:</b> Across different <b>{readable_name.lower()}</b> codes, conversion rates hover close to the {overall_avg:.1f}% baseline (apart from tiny sample codes with wide error bars).",
                (
                    f"<b>How to read it:</b> Cramér's V ({cramers_v:.4f}) is below the 0.10 rule-of-thumb for a meaningful real-world effect, even if the p-value is small."
                    if weak else
                    f"<b>How to read it:</b> Cramér's V ({cramers_v:.4f}) reaches the 0.10 rule-of-thumb, so differences between codes are large enough to investigate (small codes still have wide error bars)."
                ),
                "<b>Takeaway:</b> Compare this with the Live Predictor's force-balance scale to see how much the models actually rely on browsing behavior versus device or region.",
            ],
            tech_stats_line,
        )
