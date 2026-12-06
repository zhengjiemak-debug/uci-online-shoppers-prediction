
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from main import INK, NEUTRAL_BAR, ORANGE, PERIWINKLE, PRIMARY, render_fig, render_table

RAW_PREDICTORS = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues",
    "SpecialDay", "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
    "VisitorType", "Weekend",
]

ENGINEERED_FEATURES = [
    ("Total_Pages", "Administrative + Informational + ProductRelated", "Overall navigation depth in a single number"),
    (
        "Total_Duration",
        "Administrative_Duration + Informational_Duration + ProductRelated_Duration",
        "Overall time the visitor stayed engaged",
    ),
    (
        "Product_Duration_Ratio",
        "ProductRelated_Duration ÷ (Total_Duration + 1e-5)",
        "Share of time spent on product pages (shopping focus)",
    ),
]


def _back_to_dashboard():
    for k in ("view", "focus", "jump"):
        if k in st.query_params:
            del st.query_params[k]
    st.session_state["active_lab"] = None
    st.rerun()


def _big_number(text: str, color: str) -> None:
    st.markdown(f"<div style='font-size:2.8rem;font-weight:800;color:{color};'>{text}</div>", unsafe_allow_html=True)


def render(assets: dict) -> None:
    if st.button("← Back to Dashboard", type="secondary"):
        _back_to_dashboard()

    meta = assets["audit_meta"]
    raw_df = assets["raw_df"]
    feature_cols = assets["feature_cols"]
    X_train = assets["X_train"]
    X_test = assets["X_test"]
    stats = assets["stats"]

    raw_n, dup_n, clean_n = meta["raw_total_rows"], meta["raw_dup_rows"], meta["clean_rows"]
    train_n, test_n = meta["train_rows"], meta["test_rows"]
    train_pos, test_pos = meta["train_pos_rate"], meta["test_pos_rate"]
    n_feat = meta["n_features"]
    n_pred = len([c for c in RAW_PREDICTORS if c in raw_df.columns])
    n_eng = len([f for f, _, _ in ENGINEERED_FEATURES if f in feature_cols])
    n_encoded = n_feat - n_eng
    split_ok = train_n + test_n == clean_n
    clean_rate = float(raw_df["Revenue_Int"].mean() * 100)

    remaining_dups = int(raw_df.drop(columns=["Outcome", "Log_PageValues", "Log_Product_Duration", "Revenue_Int", "SpecialDay_Group", "Weekend_Group"], errors="ignore").duplicated().sum())
    h_tr = set(pd.util.hash_pandas_object(X_train, index=False))
    h_te = pd.util.hash_pandas_object(X_test, index=False)
    overlap_rows = int(h_te.isin(h_tr).sum())

    st.markdown(
        f"""
        <div class="hero-banner" style="padding: 22px 30px; margin-bottom: 18px;">
            <div class="hero-eyebrow">DESCRIPTIVE ANALYSIS · DATASET AUDIT</div>
            <div class="hero-title" style="font-size: 2.3rem !important;">Dataset Audit: Cleaning, Splitting &amp; Leakage-Free Feature Pipeline</div>
            <div class="hero-sub" style="font-size: 1.45rem !important;">
                How <b>{raw_n:,}</b> raw UCI sessions became <b>{clean_n:,}</b> clean records, a stratified
                <b>{train_n:,} / {test_n:,}</b> Train–Test split and a <b>{n_feat}</b>-dimension modelling matrix.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        with st.container(border=True):
            st.caption("RAW → CLEAN SESSIONS")
            _big_number(f"{raw_n:,} → {clean_n:,}", PRIMARY)
            leak_note = (
                "Duplicates are dropped **before** the split, so an identical session cannot sit in both Train and Test."
                if split_ok
                else "Check the Train + Test row count against the clean total."
            )
            st.markdown(f"Removed **{dup_n:,}** exact duplicate rows (**{dup_n / raw_n * 100:.1f}%**). {leak_note}")
    with k2:
        with st.container(border=True):
            st.caption("STRATIFIED TRAIN / TEST SPLIT")
            _big_number(f"{train_n:,} / {test_n:,}", ORANGE)
            st.markdown(
                f"Buyer rate is **{train_pos:.2f}%** in Train vs **{test_pos:.2f}%** in Test "
                f"(gap **{abs(train_pos - test_pos):.2f} pp**), so the rare buyer class is represented evenly."
            )
    with k3:
        with st.container(border=True):
            st.caption("FINAL FEATURE MATRIX")
            _big_number(f"{n_feat} dimensions", INK)
            st.markdown(
                f"**{n_pred}** raw predictors become **{n_encoded}** encoded columns, then **{n_feat}** after adding "
                f"**{n_eng}** engineered interaction features."
            )

    with st.container(border=True):
        st.markdown('<h2 class="sec-title">1. Data Cleaning &amp; Stratified Split Funnel</h2>', unsafe_allow_html=True)
        c_left, c_right = st.columns([1.25, 1.0], gap="large")

        with c_left:
            stages = [
                "Raw UCI CSV",
                "After deduplication",
                f"Train set ({train_n / clean_n * 100:.0f}%)",
                f"Test set ({test_n / clean_n * 100:.0f}%)",
            ]
            counts = [raw_n, clean_n, train_n, test_n]
            colors = [NEUTRAL_BAR, PRIMARY, "#2A9D76", PERIWINKLE]

            fig, ax = plt.subplots(figsize=(7.2, 4.4))
            ypos = list(range(len(stages)))[::-1]
            bars = ax.barh(ypos, counts, color=colors, height=0.55)
            ax.set_yticks(ypos)
            ax.set_yticklabels(stages)
            ax.set_xlim(0, max(counts) * 1.2)
            ax.set_xlabel("Number of session records")
            ax.set_title("Records at Each Pipeline Stage", fontweight="bold", pad=14)
            ax.grid(False, axis="y")
            ax.grid(True, axis="x")
            for bar in bars:
                w = bar.get_width()
                ax.text(
                    w + max(counts) * 0.012, bar.get_y() + bar.get_height() / 2, f"{int(w):,}",
                    va="center", ha="left", fontsize=15.6, fontweight="bold", color=INK,
                )
            render_fig(fig)
            plt.close(fig)

        with c_right:
            st.markdown("**Row Accounting**")
            funnel_df = pd.DataFrame(
                {
                    "Stage": ["Raw UCI CSV", "After deduplication", "Train set", "Test set"],
                    "Rows": [f"{raw_n:,}", f"{clean_n:,}", f"{train_n:,}", f"{test_n:,}"],
                    "Change": [
                        "—",
                        f"−{dup_n:,} duplicates",
                        f"{train_n / clean_n * 100:.1f}% of clean",
                        f"{test_n / clean_n * 100:.1f}% of clean",
                    ],
                    "Buyer Rate": ["—", f"{clean_rate:.2f}%", f"{train_pos:.2f}%", f"{test_pos:.2f}%"],
                }
            )
            render_table(funnel_df, right_cols=["Rows", "Change", "Buyer Rate"])
            st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)
            if split_ok:
                st.success(f"**Row check passed:** {train_n:,} + {test_n:,} = {clean_n:,} clean sessions, nothing lost or duplicated by the split.")
            else:
                st.warning(f"**Row check:** {train_n:,} + {test_n:,} = {train_n + test_n:,}, which differs from {clean_n:,} clean sessions.")

    with st.container(border=True):
        st.markdown('<h2 class="sec-title">2. Feature Engineering &amp; Zero-Leakage Audit</h2>', unsafe_allow_html=True)
        f_left, f_right = st.columns([1.0, 1.25], gap="large")

        with f_left:
            labels = ["Raw predictors", "After encoding", f"Final matrix\n(+{n_eng} engineered)"]
            dims = [n_pred, n_encoded, n_feat]
            fig_f, ax_f = plt.subplots(figsize=(6.0, 4.6))
            bars_f = ax_f.bar(labels, dims, color=[NEUTRAL_BAR, "#68B698", PRIMARY], width=0.5)
            ax_f.set_ylim(0, max(dims) * 1.22)
            ax_f.set_ylabel("Number of feature columns")
            ax_f.set_title("Feature Space Expansion", fontweight="bold", pad=14)
            for bar in bars_f:
                h = bar.get_height()
                ax_f.text(
                    bar.get_x() + bar.get_width() / 2, h + max(dims) * 0.02, f"{int(h)}",
                    ha="center", va="bottom", fontsize=16.9, fontweight="bold", color=INK,
                )
            render_fig(fig_f)
            plt.close(fig_f)

        with f_right:
            st.markdown("**Pre-Modelling Integrity Checks**")
            gap_pp = abs(train_pos - test_pos)
            checks = [
                ("Missing values in raw data", f"{meta['raw_missing_vals']:,}", "PASS ✓" if meta["raw_missing_vals"] == 0 else "REVIEW"),
                ("Post-dedup duplicates remaining", f"{remaining_dups:,} ({dup_n:,} dropped)", "PASS ✓" if remaining_dups == 0 else "REVIEW"),
                ("Train / Test exact row overlap", f"{overlap_rows:,} rows", "PASS ✓" if overlap_rows == 0 else "REVIEW"),
                ("NaN / Inf in Train + Test matrices", f"{meta['nan_inf_count']:,}", "PASS ✓" if meta["nan_inf_count"] == 0 else "REVIEW"),
                ("Zero-variance feature columns", f"{meta['zero_var_count']:,}", "PASS ✓" if meta["zero_var_count"] == 0 else "REVIEW"),
                ("Train / Test column alignment", "Identical" if meta["col_aligned"] else "Mismatch", "PASS ✓" if meta["col_aligned"] else "REVIEW"),
                ("Buyer-rate gap, Train vs Test", f"{gap_pp:.2f} pp", "PASS ✓" if gap_pp < 0.5 else "REVIEW"),
                ("Train + Test = clean rows", f"{train_n + test_n:,}", "PASS ✓" if split_ok else "REVIEW"),
            ]
            render_table(
                pd.DataFrame(checks, columns=["Check", "Result", "Status"]),
                right_cols=["Result"],
                status_cols=["Status"],
            )

        st.markdown('<div style="height: 14px;"></div>', unsafe_allow_html=True)
        st.markdown("**Engineered Interaction Features**")
        render_table(pd.DataFrame(ENGINEERED_FEATURES, columns=["Feature", "Formula", "Why it helps"]))

        st.markdown(
            f"""
            <div class="eda-note">
                <div class="eda-note-title">Why this pipeline stays leakage-free</div>
                <ul>
                    <li><b>Learn from Train only:</b> the robust-scaling medians / IQRs and the <code>SpecialDay</code> min–max used by this dashboard's live predictor are computed from the <b>training partition only</b>, so Test sessions never influence them.</li>
                    <li><b>No identical sessions on both sides:</b> exact duplicates are removed before the split, and Train + Test add up to the clean total.</li>
                    <li><b>Rapid-bounce rows are kept:</b> <b>{meta['fast_exit_prod']:,}</b> sessions viewed product pages (<code>ProductRelated &gt; 0</code>) but recorded <code>0 s</code> of duration. They are genuine fast-exit signals rather than errors, so they stay in the data.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div style="height: 14px;"></div>', unsafe_allow_html=True)
        with st.expander("Statistical Proof of Zero Data Leakage (Inverse-Scaling Verification)", expanded=True):
            st.markdown(
                "Under **Robust Scaling** ($x_{\\text{scaled}} = \\frac{\\log(1 + x) - \\text{Median}_{\\text{train}}}{\\text{IQR}_{\\text{train}}}$), "
                "if the scaler was fitted **strictly on `X_train`**, then every continuous feature in `X_train` must have "
                "**Post-Scale Median = 0.000000** and **Post-Scale IQR = 1.000000**, whereas `X_test` (transformed using Train's parameters) "
                "will naturally deviate slightly from `0` and `1`:"
            )

            proof_cols = [
                c for c in ["ProductRelated", "ProductRelated_Duration", "ExitRates", "Total_Pages", "Total_Duration"]
                if c in X_train.columns and c in X_test.columns
            ]

            proof_rows = []
            max_train_err = 0.0
            for col in proof_cols:
                tr_vals = X_train[col].to_numpy(dtype=float)
                te_vals = X_test[col].to_numpy(dtype=float)

                tr_med = float(np.median(tr_vals))
                tr_iqr = float(np.percentile(tr_vals, 75) - np.percentile(tr_vals, 25))
                te_med = float(np.median(te_vals))
                te_iqr = float(np.percentile(te_vals, 75) - np.percentile(te_vals, 25))

                max_train_err = max(max_train_err, abs(tr_med - 0.0), abs(tr_iqr - 1.0))

                if col in stats["skewed"]:
                    raw_log_med, raw_log_iqr = stats["skewed"][col]
                elif col == "Total_Pages":
                    raw_log_med, raw_log_iqr = stats["total_pages"]
                else:
                    raw_log_med, raw_log_iqr = stats["total_duration"]

                proof_rows.append({
                    "Feature (Log-Robust)": col,
                    "Stored Train Log-Median / IQR": f"{raw_log_med:.4f} / {raw_log_iqr:.4f}",
                    "X_train Post-Scale Median": f"{tr_med:.6f}",
                    "X_train Post-Scale IQR": f"{tr_iqr:.6f}",
                    "X_test Post-Scale Median": f"{te_med:+.6f}",
                    "X_test Post-Scale IQR": f"{te_iqr:.6f}",
                })

            render_table(
                pd.DataFrame(proof_rows),
                right_cols=[
                    "Stored Train Log-Median / IQR",
                    "X_train Post-Scale Median",
                    "X_train Post-Scale IQR",
                    "X_test Post-Scale Median",
                    "X_test Post-Scale IQR",
                ],
            )

            if max_train_err < 1e-9:
                st.success(
                    f"**Mathematical Proof Confirmed (Max Train Deviation = {max_train_err:.2e}):** "
                    "`X_train` exhibits exact `0.000000` medians and `1.000000` IQRs across all continuous features, "
                    "while `X_test` shows uncontaminated out-of-sample shifts—proving zero parameter leakage from the test set."
                )
            else:
                st.warning(f"Scaler deviation detected: max error = {max_train_err:.4e}")