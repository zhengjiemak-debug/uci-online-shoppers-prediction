
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from main import INK, NEUTRAL_BAR, ORANGE, PRIMARY, legend_below, render_fig, render_table


def _back_to_dashboard():
    for k in ("view", "focus", "jump"):
        if k in st.query_params:
            del st.query_params[k]
    st.session_state["active_lab"] = None
    st.rerun()


def _big_number(text: str, color: str) -> None:
    st.markdown(f"<div style='font-size:2.8rem;font-weight:800;color:{color};'>{text}</div>", unsafe_allow_html=True)


def _calendar_segments(raw_df: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("Weekday", ~raw_df["Weekend"]),
        ("Weekend", raw_df["Weekend"]),
        ("Normal Day (SpecialDay = 0)", raw_df["SpecialDay"] == 0),
        ("Near Special Day (> 0)", raw_df["SpecialDay"] > 0),
    ]
    rows = []
    for label, mask in specs:
        sub = raw_df[mask]
        rows.append({"Segment": label, "Sessions": len(sub), "Buyers": int(sub["Revenue_Int"].sum())})
    return pd.DataFrame(rows)


def _code_segments(raw_df: pd.DataFrame, col: str, prefix: str, min_n: int, top_n: int = 12):
    g = raw_df.groupby(col)["Revenue_Int"].agg(Sessions="count", Buyers="sum").reset_index()
    g["Segment"] = prefix + " " + g[col].astype(str)
    hidden = int((g["Sessions"] < min_n).sum())
    g = g[g["Sessions"] >= min_n].sort_values("Sessions", ascending=False).head(top_n)
    return g[["Segment", "Sessions", "Buyers"]].reset_index(drop=True), hidden


def render(assets: dict) -> None:
    if st.button("← Back to Dashboard", type="secondary"):
        _back_to_dashboard()

    raw_df = assets["raw_df"]
    total = len(raw_df)
    buyers = int(raw_df["Revenue_Int"].sum())
    non_buyers = total - buyers
    buy_rate = buyers / total * 100
    non_rate = 100 - buy_rate
    ratio = non_buyers / buyers if buyers else float("nan")

    st.markdown(
        f"""
        <div class="hero-banner" style="padding: 22px 30px; margin-bottom: 18px;">
            <div class="hero-eyebrow">DESCRIPTIVE ANALYSIS · CONVERSION OVERVIEW</div>
            <div class="hero-title" style="font-size: 2.3rem !important;">Overall Conversion: Class Imbalance &amp; Where Buyers Come From</div>
            <div class="hero-sub" style="font-size: 1.45rem !important;">
                Only <b>{buy_rate:.1f}%</b> of <b>{total:,}</b> sessions end in a purchase. This page shows how lopsided the target is
                and which visitor, calendar and traffic segments convert above or below the storewide average.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        with st.container(border=True):
            st.caption("NO PURCHASE (REVENUE = 0)")
            _big_number(f"{non_rate:.1f}%", INK)
            st.markdown(f"**{non_buyers:,}** sessions end without a purchase.")
    with k2:
        with st.container(border=True):
            st.caption("PURCHASE (REVENUE = 1)")
            _big_number(f"{buy_rate:.1f}%", PRIMARY)
            st.markdown(f"**{buyers:,}** sessions convert into an order.")
    with k3:
        with st.container(border=True):
            st.caption("IMBALANCE RATIO")
            _big_number(f"{ratio:.1f} : 1", ORANGE)
            st.markdown("Non-buyers for every single buyer, so the buyer class is easy for a model to overlook.")

    with st.container(border=True):
        st.markdown('<h2 class="sec-title">1. Class Imbalance Landscape</h2>', unsafe_allow_html=True)
        c_left, c_right = st.columns([1.0, 1.15], gap="large")

        with c_left:
            fig, ax = plt.subplots(figsize=(6.0, 4.6))
            labels = ["No Purchase (0)", "Purchase (1)"]
            shares = [non_rate, buy_rate]
            counts = [non_buyers, buyers]
            bars = ax.bar(labels, shares, color=[NEUTRAL_BAR, PRIMARY], width=0.45)
            ax.set_ylim(0, 105)
            ax.set_ylabel("Share of all sessions (%)")
            ax.set_title("Target Class Distribution", fontweight="bold", pad=14)
            for bar, share, cnt in zip(bars, shares, counts):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, share + 2,
                    f"{share:.1f}%\n(n = {cnt:,})",
                    ha="center", va="bottom", fontsize=15.6, fontweight="bold", color=INK,
                )
            render_fig(fig)
            plt.close(fig)

        with c_right:
            st.markdown("**Class Counts**")
            render_table(
                pd.DataFrame(
                    {
                        "Class": ["No Purchase (0)", "Purchase (1)", "Total"],
                        "Sessions": [f"{non_buyers:,}", f"{buyers:,}", f"{total:,}"],
                        "Share": [f"{non_rate:.2f}%", f"{buy_rate:.2f}%", "100.00%"],
                    }
                ),
                right_cols=["Sessions", "Share"],
            )
            st.markdown(
                f"""
                <div class="eda-note">
                    <div class="eda-note-title">Why Accuracy alone is misleading</div>
                    <ul>
                        <li>A lazy model that always predicts <b>"No Purchase"</b> is right <b>{non_rate:.1f}%</b> of the time, yet finds <b>0 of {buyers:,}</b> real buyers.</li>
                        <li>That is why this project judges models by <b>F1-Score (&gt; 0.65)</b> and <b>ROC-AUC (&gt; 0.85)</b> instead of Accuracy.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown('<h2 class="sec-title">2. Conversion by Context Segment</h2>', unsafe_allow_html=True)

        dim = st.radio(
            "Select segment dimension:",
            ["Calendar & Events", "Traffic Source", "Region"],
            horizontal=True,
        )
        min_n = 100
        if dim != "Calendar & Events":
            min_n = st.slider(
                "Hide groups with fewer sessions than:",
                min_value=20, max_value=500, value=100, step=20,
                help="Very small groups have noisy conversion rates, so they are hidden by default.",
            )

        if dim == "Calendar & Events":
            seg = _calendar_segments(raw_df)
            hidden = 0
            note = "Weekday vs Weekend and Normal Day vs Near Special Day are two separate comparisons."
        elif dim == "Traffic Source":
            seg, hidden = _code_segments(raw_df, "TrafficType", "Traffic", min_n)
            note = "Top 12 traffic sources by session volume (anonymized UCI codes)."
        else:
            seg, hidden = _code_segments(raw_df, "Region", "Region", min_n)
            note = "Regions by session volume (anonymized UCI codes)."

        if seg.empty:
            st.info("No group has enough sessions at this threshold. Lower the minimum to see results.")
            return

        seg = seg.copy()
        seg["Conv"] = seg["Buyers"] / seg["Sessions"] * 100
        seg["Lift"] = seg["Conv"] - buy_rate

        seg_left, seg_right = st.columns([1.3, 1.0], gap="large")
        with seg_left:
            order = seg.sort_values("Conv", ascending=True).reset_index(drop=True)
            colors = [PRIMARY if v >= buy_rate else NEUTRAL_BAR for v in order["Conv"]]
            height = float(np.clip(1.5 + 0.5 * len(order), 4.4, 8.0))
            fig_s, ax_s = plt.subplots(figsize=(7.4, height))
            bars_s = ax_s.barh(order["Segment"], order["Conv"], color=colors, height=0.62)
            ax_s.axvline(buy_rate, color=ORANGE, linestyle="--", linewidth=2.0, label=f"Storewide Avg ({buy_rate:.1f}%)")
            ax_s.set_xlim(0, order["Conv"].max() * 1.28)
            ax_s.set_xlabel("Conversion rate (%)")
            ax_s.set_title(f"Conversion Rate by {dim}", fontweight="bold", pad=14)
            ax_s.grid(False, axis="y")
            ax_s.grid(True, axis="x")
            for bar, conv, n in zip(bars_s, order["Conv"], order["Sessions"]):
                ax_s.text(
                    conv + order["Conv"].max() * 0.015, bar.get_y() + bar.get_height() / 2,
                    f"{conv:.1f}%  (n = {n:,})", va="center", ha="left", fontsize=14.3, fontweight="bold", color=INK,
                )
            legend_below(ax_s, ncol=1, offset=-0.2 if len(order) > 4 else -0.26)
            render_fig(fig_s)
            plt.close(fig_s)

        with seg_right:
            st.markdown("**Segment Table**")
            table = pd.DataFrame(
                {
                    "Segment": seg["Segment"],
                    "Sessions": [f"{x:,}" for x in seg["Sessions"]],
                    "Buyers": [f"{x:,}" for x in seg["Buyers"]],
                    "Conv. Rate": [f"{x:.2f}%" for x in seg["Conv"]],
                    "vs Avg": [f"{x:+.1f} pp" for x in seg["Lift"]],
                }
            )
            render_table(table, right_cols=["Sessions", "Buyers", "Conv. Rate", "vs Avg"])
            st.caption(note + (f" {hidden} small group(s) hidden." if hidden else ""))

            best = seg.loc[seg["Conv"].idxmax()]
            worst = seg.loc[seg["Conv"].idxmin()]
            st.info(
                f"**Highest:** {best['Segment']} converts at **{best['Conv']:.1f}%** ({best['Lift']:+.1f} pp vs average). "
                f"**Lowest:** {worst['Segment']} converts at **{worst['Conv']:.1f}%** ({worst['Lift']:+.1f} pp)."
            )