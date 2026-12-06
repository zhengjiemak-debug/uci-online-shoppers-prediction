import json
import os
from io import BytesIO

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components

from main import (
    CRIMSON_HIGHLIGHT,
    INK,
    MODELS_DIR,
    MONTH_LIST,
    MUTED,
    NEUTRAL_BAR,
    ORANGE,
    PERIWINKLE,
    JUMP_TARGETS,
    PRIMARY,
    VISITOR_LIST,
    compute_oof_policy_thresholds,
    compute_plugin_oof_policy,
    derive_policy_thresholds,
    legend_below,
    render_fig,
    safe_joblib_load,
)

ALLOWED_PLUGIN_MODELS = {
    "ann_model.pkl": "Artificial Neural Network (Tuned MLP)",
}


def _extract_feature_names(clf):
    for obj in (clf, getattr(clf, "estimator_", None), getattr(clf, "estimator", None)):
        if obj is not None and hasattr(obj, "feature_names_in_"):
            return list(obj.feature_names_in_)
    if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        inner = clf.calibrated_classifiers_[0].estimator
        if hasattr(inner, "feature_names_in_"):
            return list(inner.feature_names_in_)
    return None


@st.cache_resource(show_spinner=False)
def discover_dynamic_models(models_dir: str, expected_cols: tuple) -> tuple:
    discovered, errors = {}, []
    if not os.path.isdir(models_dir):
        return discovered, errors

    expected_list = list(expected_cols)
    for fname, label in ALLOWED_PLUGIN_MODELS.items():
        fpath = os.path.join(models_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            clf = safe_joblib_load(fpath)
        except Exception as exc:
            errors.append(f"{fname}: failed to load ({exc})")
            continue

        if not hasattr(clf, "predict_proba"):
            errors.append(f"{fname}: no predict_proba()")
            continue

        f_names = _extract_feature_names(clf)
        if f_names is not None and f_names != expected_list:
            errors.append(f"{fname}: feature columns do not match the training matrix")
            continue

        try:
            probe = pd.DataFrame(np.zeros((1, len(expected_list))), columns=expected_list)
            if clf.predict_proba(probe).shape != (1, 2):
                continue
        except Exception as exc:
            errors.append(f"{fname}: probe prediction failed ({exc})")
            continue

        discovered[label] = {"model": clf, "path": fpath, "filename": fname}

    return discovered, errors


@st.cache_resource(show_spinner=False)
def _derive_plugin_policy(_clf, _X_train: pd.DataFrame, _y_train: pd.Series, model_path: str, mtime: float = 0.0) -> dict:
    if not os.path.exists(model_path):
        candidate = os.path.join(MODELS_DIR, os.path.basename(model_path))
        if os.path.exists(candidate):
            model_path = candidate
    return compute_plugin_oof_policy(_clf, _X_train, _y_train, model_path)


def scroll_to_expander(jump_key: str):
    label = json.dumps(JUMP_TARGETS[jump_key])
    components.html(
        f"""<script>
        (function () {{
            var doc = window.parent.document, label = {label}, tries = 0;
            var timer = setInterval(function () {{
                tries += 1;
                var exps = Array.prototype.slice.call(doc.querySelectorAll('div[data-testid="stExpander"]'));
                var target = exps.find(function (x) {{
                    var s = x.querySelector("summary");
                    return s && s.innerText.indexOf(label) !== -1;
                }});
                if (target) {{
                    clearInterval(timer);
                    var det = target.querySelector("details");
                    if (det && !det.open) {{ target.querySelector("summary").click(); }}
                    target.style.scrollMarginTop = "90px";
                    setTimeout(function () {{ target.scrollIntoView({{ behavior: "smooth", block: "start" }}); }}, 300);
                }} else if (tries > 50) {{
                    clearInterval(timer);
                }}
            }}, 150);
        }})();
        </script>""",
        height=0,
    )


def preprocess_single_session(input_dict: dict, feature_cols: list, stats: dict) -> pd.DataFrame:
    df_in = pd.DataFrame([input_dict])

    num_nonneg_cols = [
        "Administrative", "Administrative_Duration",
        "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration",
        "BounceRates", "ExitRates", "PageValues",
    ]
    for col in num_nonneg_cols:
        df_in[col] = np.clip(df_in[col].astype(float), 0.0, None)

    tot_pages = df_in["Administrative"] + df_in["Informational"] + df_in["ProductRelated"]
    tot_dur = (
        df_in["Administrative_Duration"]
        + df_in["Informational_Duration"]
        + df_in["ProductRelated_Duration"]
    )
    prod_ratio = df_in["ProductRelated_Duration"] / (tot_dur + 1e-5)

    for col, (med, iqr) in stats["skewed"].items():
        df_in[col] = (np.log1p(df_in[col]) - med) / iqr

    sd_min, sd_max = stats["special_day"]
    if abs(sd_max - sd_min) < 1e-12:
        df_in["SpecialDay"] = 0.0
    else:
        df_in["SpecialDay"] = (df_in["SpecialDay"] - sd_min) / (sd_max - sd_min)

    tp_med, tp_iqr = stats["total_pages"]
    df_in["Total_Pages"] = (np.log1p(tot_pages) - tp_med) / tp_iqr

    td_med, td_iqr = stats["total_duration"]
    df_in["Total_Duration"] = (np.log1p(tot_dur) - td_med) / td_iqr

    pr_min, pr_max = stats["prod_ratio"]
    df_in["Product_Duration_Ratio"] = (prod_ratio - pr_min) / (pr_max - pr_min + 1e-8)

    cat_cols = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
    for c in cat_cols:
        df_in[c] = df_in[c].astype(str)
    df_in["Weekend"] = int(df_in["Weekend"].iloc[0])

    df_encoded = pd.get_dummies(df_in, columns=cat_cols, dtype=int)
    df_aligned = df_encoded.reindex(columns=feature_cols, fill_value=0)
    return df_aligned


def field_label(text: str):
    st.markdown(f'<div class="field-label">{text}</div>', unsafe_allow_html=True)


def render_eda_note(title: str, bullets: list):
    items_html = "".join(f"<li>{b}</li>" for b in bullets)
    st.markdown(
        f"""
        <div class="eda-note">
            <div class="eda-note-title">{title}</div>
            <ul>{items_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def compute_scale_blocks(
    X_ready: pd.DataFrame,
    feature_cols: list,
    active_prob_model,
    stats: dict,
    raw_session: dict,
    overall_conv: float,
    X_background: pd.DataFrame = None,
    n_background: int = 64,
):
    from itertools import combinations
    from math import factorial

    p_orig = float(active_prob_model.predict_proba(X_ready)[0][1])

    month_cols = [c for c in feature_cols if c.startswith("Month_")]
    vis_cols = [c for c in feature_cols if c.startswith("VisitorType_")]
    depth_cols = [
        c for c in (
            "Administrative", "Administrative_Duration",
            "Informational", "Informational_Duration",
            "ProductRelated", "ProductRelated_Duration",
            "Total_Pages", "Total_Duration", "Product_Duration_Ratio",
        ) if c in feature_cols
    ]
    groups = [
        ("PageValues", [c for c in ["PageValues"] if c in feature_cols]),
        ("Bounce & Exit", [c for c in ["BounceRates", "ExitRates"] if c in feature_cols]),
        ("Browse Depth", depth_cols),
        ("Seasonality", month_cols),
        ("Visitor Type", vis_cols),
    ]
    used = {c for _, cols in groups for c in cols}
    groups.append(("Day & Device", [c for c in feature_cols if c not in used]))
    k = len(groups)

    if X_background is None or len(X_background) == 0:
        X_background = pd.concat([X_ready] * 1, ignore_index=True)
    bg = X_background[feature_cols]
    if len(bg) > n_background:
        bg = bg.sample(n=n_background, random_state=0)
    bg = bg.reset_index(drop=True)
    n_bg = len(bg)
    cur = X_ready.iloc[0]

    masks = list(range(1 << k))
    frames = []
    for m in masks:
        f = bg.copy()
        for gi, (_, cols) in enumerate(groups):
            if (m >> gi) & 1:
                for c in cols:
                    f[c] = cur[c]
        frames.append(f)
    probs = active_prob_model.predict_proba(pd.concat(frames, ignore_index=True)[feature_cols])[:, 1]
    value = {m: float(probs[i * n_bg:(i + 1) * n_bg].mean()) for i, m in enumerate(masks)}

    p_base = value[0]
    shap = [0.0] * k
    for gi in range(k):
        for size in range(k):
            w = factorial(size) * factorial(k - size - 1) / factorial(k)
            for others in combinations([j for j in range(k) if j != gi], size):
                m = sum(1 << j for j in others)
                shap[gi] += w * (value[m | (1 << gi)] - value[m])
    deltas = shap

    pv_val = float(raw_session["PageValues"])
    er_val = float(raw_session["ExitRates"])
    br_val = float(raw_session["BounceRates"])
    dur_val = float(raw_session["ProductRelated_Duration"])
    m_val = str(raw_session["Month"])
    v_val = str(raw_session["VisitorType"])
    sd_val = float(raw_session["SpecialDay"])

    labels_meta = [
        ("PageValues", f"Checkout PageVal (${pv_val:.0f})" if pv_val > 0 else "Zero PageValues ($0)"),
        ("Bounce & Exit", "Low Bounce/Exit" if (er_val <= 0.05 and br_val <= 0.02) else "High Exit Friction"),
        ("Browse Depth", f"Deep Browse ({dur_val/60:.0f}m)" if dur_val >= 1200 else f"Short Browse ({dur_val/60:.0f}m)"),
        ("Seasonality", f"{m_val} Peak Season" if m_val in ("Nov", "Oct", "Sep") else f"{m_val} Calendar"),
        ("Visitor Type", "New Shopper" if v_val == "New_Visitor" else ("Returning Shopper" if v_val == "Returning_Visitor" else "Other Visitor")),
        ("Day & Device", f"Holiday ({sd_val:.1f})" if sd_val > 0 else ("Weekend + Device" if raw_session["Weekend"] else "Weekday + Device")),
    ]

    blocks = []
    for (group_name, human_label), d_prob in zip(labels_meta, deltas):
        delta_pct = d_prob * 100.0
        blocks.append({
            "group": group_name,
            "label": human_label,
            "delta_pct": delta_pct,
            "abs_pct": abs(delta_pct),
            "disp": f"{delta_pct:+.1f}pp",
        })

    hidden_net_pct = sum(b["delta_pct"] for b in blocks if abs(b["delta_pct"]) <= 0.15)

    return {
        "blocks": blocks,
        "p_base_pct": p_base * 100.0,
        "p_orig_pct": p_orig * 100.0,
        "hidden_net_pct": hidden_net_pct,
        "overall_conv_pct": overall_conv,
    }


def build_decision_scale_html(
    scale_info: dict,
    threshold: float,
    month: str,
    special_day: float,
    weekend: bool,
):
    blocks = scale_info["blocks"]
    p_base_pct = scale_info["p_base_pct"]
    p_orig_pct = scale_info["p_orig_pct"]
    thresh_pct = threshold * 100.0

    if month in ["Feb", "Dec"]:
        season_name, sky_bg, floor_bg = f"Winter · {month}", "#F4F8FD", "#E6EFFA"
    elif month in ["Mar", "May"]:
        season_name, sky_bg, floor_bg = f"Spring · {month}", "#F4FBF7", "#E4F5EC"
    elif month in ["June", "Jul", "Aug"]:
        season_name, sky_bg, floor_bg = f"Summer · {month}", "#FFFDF5", "#FEF6DC"
    else:
        season_name, sky_bg, floor_bg = f"Autumn · {month}", "#FFF9F3", "#FFEFDF"

    left_blocks = [b for b in blocks if b["delta_pct"] < -0.15]
    right_blocks = [b for b in blocks if b["delta_pct"] > 0.15]
    left_blocks.sort(key=lambda x: x["abs_pct"], reverse=True)
    right_blocks.sort(key=lambda x: x["abs_pct"], reverse=True)

    left_total = sum(b["abs_pct"] for b in left_blocks)
    right_total = sum(b["abs_pct"] for b in right_blocks)

    margin_vs_cutoff = p_orig_pct - thresh_pct
    angle_deg = float(np.clip(margin_vs_cutoff * 0.45, -11.5, 11.5))
    angle_rad = np.deg2rad(angle_deg)

    cx, cy = 310.0, 212.0
    arm_len = 162.0
    pan_drop = 92.0

    lx0, ly0 = cx - arm_len, cy
    rx0, ry0 = cx + arm_len, cy
    l_pan_y0 = ly0 + pan_drop
    r_pan_y0 = ry0 + pan_drop

    lx1 = cx - arm_len * np.cos(angle_rad)
    ly1 = cy - arm_len * np.sin(angle_rad)
    rx1 = cx + arm_len * np.cos(angle_rad)
    ry1 = cy + arm_len * np.sin(angle_rad)

    l_dx, l_dy = lx1 - lx0, ly1 - ly0
    r_dx, r_dy = rx1 - rx0, ry1 - ry0

    red_shades = ["#B91C1C", "#DC2626", "#E11D48", "#F43F5E", "#FB7185", "#FDA4AF"]
    green_shades = ["#047857", "#059669", "#10B981", "#16A34A", "#22C55E", "#4ADE80"]

    drop_dur = 0.42
    stagger = 0.14
    total_blocks = len(left_blocks) + len(right_blocks)
    tilt_start = round(0.18 + total_blocks * stagger + drop_dur * 0.85, 2)
    tilt_dur = 0.55

    def _layout_stack(side_blocks, center_x, pan_y, shades, is_left):
        n = len(side_blocks)
        if n == 0:
            return []
        max_stack_h = pan_drop - 14.0
        gap = 2.5 if n >= 4 else 3.5
        raw_heights = [float(np.clip(24 + b["abs_pct"] * 0.35, 22, 34)) for b in side_blocks]
        total_raw = sum(raw_heights) + gap * (n - 1)
        scale_f = min(1.0, max_stack_h / max(total_raw, 1.0))

        items = []
        curr_y = pan_y - 4.0
        for idx, (b, rh) in enumerate(zip(side_blocks, raw_heights)):
            bh = max(17.5, rh * scale_f)
            bw = int(np.clip(218 + b["abs_pct"] * 0.75, 218, 256))
            curr_y -= bh
            bx = center_x - bw / 2
            fill_col = shades[min(idx, len(shades) - 1)]
            if is_left:
                order_slot = idx * 2 if idx < len(right_blocks) else len(right_blocks) + idx
            else:
                order_slot = idx * 2 + 1 if idx < len(left_blocks) else len(left_blocks) + idx
            delay = round(0.12 + order_slot * stagger, 2)
            font_sz = 12.2 if bh < 20 else 13.2
            items.append(
                f'<g class="drop-block" style="animation-delay:{delay}s;">'
                f'<rect x="{bx:.1f}" y="{curr_y:.1f}" width="{bw}" height="{bh:.1f}" rx="5" '
                f'fill="{fill_col}" stroke="#FFFFFF" stroke-width="1.6"/>'
                f'<text x="{center_x:.1f}" y="{curr_y + bh/2 + font_sz*0.36:.1f}" font-size="{font_sz}" font-weight="700" '
                f'fill="#FFFFFF" text-anchor="middle">{b["label"]} ({b["disp"]})</text>'
                f'</g>'
            )
            curr_y -= gap
        return items

    left_svg_items = _layout_stack(left_blocks, lx0, l_pan_y0, red_shades, is_left=True)
    right_svg_items = _layout_stack(right_blocks, rx0, r_pan_y0, green_shades, is_left=False)

    hidden_net = scale_info.get("hidden_net_pct", 0.0)
    small_txt = f" {'+' if hidden_net >= 0 else '−'} {abs(hidden_net):.1f}pp (minor)" if abs(hidden_net) >= 0.05 else ""

    is_buy = p_orig_pct >= thresh_pct
    if is_buy:
        status_text = f"ABOVE {thresh_pct:.1f}% CUTOFF → PREDICTED BUY ({p_orig_pct:.1f}%)"
        status_bg, status_fg = "#DCFCE7", "#047857"
    else:
        status_text = f"BELOW {thresh_pct:.1f}% CUTOFF → LIKELY TO LEAVE ({p_orig_pct:.1f}%)"
        status_bg, status_fg = "#FEE2E2", "#B91C1C"

    day_tag = "Weekend" if weekend else "Weekday"
    holiday_tag = f" · Holiday {special_day:.1f}" if special_day > 0 else ""

    l_impact = round(0.12 + drop_dur * 0.72, 2)
    r_impact = round(0.12 + stagger + drop_dur * 0.72, 2)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: 'Inter', 'Segoe UI', sans-serif;
    overflow: hidden;
  }}

  @keyframes blockDrop {{
    0% {{
      opacity: 0;
      transform: translateY(-310px) scale(0.96);
    }}
    12% {{
      opacity: 1;
    }}
    74% {{
      opacity: 1;
      transform: translateY(5px) scale(1.01, 0.97);
    }}
    88% {{
      transform: translateY(-4px) scale(0.99, 1.02);
    }}
    100% {{
      opacity: 1;
      transform: translateY(0px) scale(1, 1);
    }}
  }}

  .drop-block {{
    opacity: 0;
    transform-box: fill-box;
    transform-origin: center bottom;
    animation: blockDrop {drop_dur}s cubic-bezier(0.22, 1, 0.36, 1) forwards;
  }}

  @keyframes beamTilt {{
    0% {{
      transform: rotate(0deg);
    }}
    65% {{
      transform: rotate({angle_deg * 1.12:.2f}deg);
    }}
    100% {{
      transform: rotate({angle_deg:.2f}deg);
    }}
  }}

  .balance-beam {{
    transform-origin: {cx:.1f}px {cy:.1f}px;
    animation: beamTilt {tilt_dur}s cubic-bezier(0.34, 1.45, 0.64, 1) {tilt_start}s forwards;
  }}

  @keyframes leftPanMotion {{
    0% {{
      transform: translate(0px, 0px);
    }}
    100% {{
      transform: translate({l_dx:.2f}px, {l_dy:.2f}px);
    }}
  }}

  @keyframes panImpact {{
    0%, 100% {{ transform: translateY(0px); }}
    45% {{ transform: translateY(6px); }}
  }}

  .left-assembly {{
    animation: leftPanMotion {tilt_dur}s cubic-bezier(0.34, 1.45, 0.64, 1) {tilt_start}s forwards;
  }}
  .left-impact-shake {{
    animation: panImpact 0.24s ease-out {l_impact}s 1;
  }}

  @keyframes rightPanMotion {{
    0% {{
      transform: translate(0px, 0px);
    }}
    100% {{
      transform: translate({r_dx:.2f}px, {r_dy:.2f}px);
    }}
  }}

  .right-assembly {{
    animation: rightPanMotion {tilt_dur}s cubic-bezier(0.34, 1.45, 0.64, 1) {tilt_start}s forwards;
  }}
  .right-impact-shake {{
    animation: panImpact 0.24s ease-out {r_impact}s 1;
  }}

  @keyframes badgePop {{
    0% {{ transform: scale(0.97); opacity: 0.8; }}
    60% {{ transform: scale(1.02); opacity: 1; }}
    100% {{ transform: scale(1); opacity: 1; }}
  }}
  .status-pill {{
    transform-box: fill-box;
    transform-origin: center;
    animation: badgePop 0.4s ease-out {tilt_start}s both;
  }}
</style>
</head>
<body>
<svg viewBox="0 0 620 405" width="100%" height="405" xmlns="http://www.w3.org/2000/svg"
     style="display:block; border-radius:14px; background:{sky_bg}; border:1px solid #DCE6E1;">

  <rect x="0" y="340" width="620" height="65" fill="{floor_bg}"/>

  <rect x="16" y="12" width="228" height="30" rx="15" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="130" y="31.5" font-size="13" font-weight="700" fill="#334155" text-anchor="middle">{season_name} · {day_tag}{holiday_tag}</text>

  <rect x="396" y="12" width="208" height="30" rx="15" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="500" y="31.5" font-size="13" font-weight="700" fill="#475569" text-anchor="middle">Avg Visitor: {p_base_pct:.1f}%</text>

  <g class="status-pill">
    <rect x="16" y="50" width="588" height="34" rx="17" fill="{status_bg}"/>
    <text x="310" y="72" font-size="13.5" font-weight="800" fill="{status_fg}" text-anchor="middle">{status_text}</text>
  </g>

  <text x="148" y="110" font-size="13.5" font-weight="800" fill="#B91C1C" text-anchor="middle">PULLING DOWN (-{left_total:.1f}pp)</text>
  <text x="472" y="110" font-size="13.5" font-weight="800" fill="#047857" text-anchor="middle">PUSHING UP (+{right_total:.1f}pp)</text>

  <path d="M 244 360 L 376 360 L 356 344 L 264 344 Z" fill="#334155"/>
  <rect x="304" y="212" width="12" height="132" rx="3" fill="#475569"/>

  <g class="left-assembly">
    <g class="left-impact-shake">
      <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 - 102:.1f}" y2="{l_pan_y0:.1f}" stroke="#64748B" stroke-width="2.2"/>
      <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + 102:.1f}" y2="{l_pan_y0:.1f}" stroke="#64748B" stroke-width="2.2"/>
      {"".join(left_svg_items)}
      <rect x="{lx0 - 130:.1f}" y="{l_pan_y0:.1f}" width="260" height="10" rx="5" fill="#B91C1C"/>
    </g>
  </g>

  <g class="right-assembly">
    <g class="right-impact-shake">
      <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 - 102:.1f}" y2="{r_pan_y0:.1f}" stroke="#64748B" stroke-width="2.2"/>
      <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + 102:.1f}" y2="{r_pan_y0:.1f}" stroke="#64748B" stroke-width="2.2"/>
      {"".join(right_svg_items)}
      <rect x="{rx0 - 130:.1f}" y="{r_pan_y0:.1f}" width="260" height="10" rx="5" fill="#047857"/>
    </g>
  </g>

  <g class="balance-beam">
    <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{rx0:.1f}" y2="{ry0:.1f}" stroke="#1E242B" stroke-width="6.5" stroke-linecap="round"/>
    <circle cx="{lx0:.1f}" cy="{ly0:.1f}" r="5.5" fill="#B91C1C"/>
    <circle cx="{rx0:.1f}" cy="{ry0:.1f}" r="5.5" fill="#059669"/>
  </g>

  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="9.5" fill="#1E7A5C" stroke="#FFFFFF" stroke-width="2.5"/>

  <text x="310" y="388" font-size="14" font-weight="700" fill="#334155" text-anchor="middle">
    Average Visitor {p_base_pct:.1f}% + Up {right_total:.1f}pp − Down {left_total:.1f}pp{small_txt} = {p_orig_pct:.1f}%
  </text>
</svg>
</body>
</html>"""


CORR_NUM_COLS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay", "Revenue_Int",
]


def _fig_to_png_bytes(fig) -> bytes:
    fig.tight_layout(pad=1.4, w_pad=3.2, h_pad=2.2)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=165, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def _eda_fig1_monthly_png(_raw_df: pd.DataFrame, n_rows: int, month: str, overall_conv: float) -> bytes:
    fig_m, (ax_vol, ax_conv) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    sns.countplot(
        data=_raw_df,
        x="Month",
        hue="Revenue",
        order=MONTH_LIST,
        palette={False: NEUTRAL_BAR, True: PRIMARY},
        ax=ax_vol,
    )
    sel_idx = MONTH_LIST.index(month)
    ax_vol.axvspan(sel_idx - 0.45, sel_idx + 0.45, color="#FFF3E3", alpha=0.65, zorder=0, label=f"Selected ({month})")
    ax_vol.set_title("A. Session Volume by Month and Purchase Outcome", fontweight="bold", pad=16)
    ax_vol.set_xlabel("Month")
    ax_vol.set_ylabel("Number of Sessions")
    handles, _ = ax_vol.get_legend_handles_labels()
    ax_vol.legend(
        handles=handles[:3],
        labels=["No Purchase (0)", "Purchase (1)", f"Selected ({month})"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=False,
    )

    monthly_conv = _raw_df.groupby("Month")["Revenue"].mean().reindex(MONTH_LIST) * 100
    m_colors = [
        ORANGE if m == month else (PRIMARY if m in ["Nov", "Oct", "Sep"] else PERIWINKLE)
        for m in monthly_conv.index
    ]
    bars = ax_conv.bar(monthly_conv.index, monthly_conv.values, width=0.58, color=m_colors, edgecolor="none")
    ax_conv.axhline(
        overall_conv, color=CRIMSON_HIGHLIGHT, linestyle="--", linewidth=1.6,
        label=f"Overall Avg ({overall_conv:.2f}%)"
    )
    ax_conv.set_title(f"B. Monthly Purchase Conversion Rate (Selected: {month})", fontweight="bold", pad=16)
    ax_conv.set_xlabel("Month")
    ax_conv.set_ylabel("Conversion Rate (%)")
    ax_conv.set_ylim(0, max(monthly_conv.values) + 5.5)
    legend_below(ax_conv, ncol=1, offset=-0.15)

    for bar in bars:
        h = bar.get_height()
        ax_conv.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.55,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=13.5,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85),
        )

    return _fig_to_png_bytes(fig_m)


@st.cache_data(show_spinner=False)
def _eda_fig2_box_png(_raw_df: pd.DataFrame, n_rows: int, page_values: float, prod_dur: float) -> bytes:
    fig_box, axes_box = plt.subplots(1, 2, figsize=(13.2, 5.8))
    palette = {"No Purchase (0)": NEUTRAL_BAR, "Purchase (1)": PRIMARY}

    sns.boxplot(
        data=_raw_df, x="Outcome", y="Log_PageValues", hue="Outcome",
        palette=palette, width=0.42, legend=False, linewidth=1.4, fliersize=3, ax=axes_box[0]
    )
    curr_log_pv = float(np.log1p(page_values))
    axes_box[0].axhline(
        curr_log_pv, color=CRIMSON_HIGHLIGHT, linestyle="--", linewidth=2.2,
        label=f"Current Session: {curr_log_pv:.2f} (Raw = {page_values:.1f})"
    )
    axes_box[0].set_title("A. Log(1 + PageValues) by Purchase Outcome", fontweight="bold", pad=16)
    axes_box[0].set_xlabel("")
    axes_box[0].set_ylabel("Log(1 + PageValues)", labelpad=10)
    axes_box[0].margins(y=0.08)
    legend_below(axes_box[0], ncol=1, offset=-0.13)

    sns.boxplot(
        data=_raw_df, x="Outcome", y="Log_Product_Duration", hue="Outcome",
        palette=palette, width=0.42, legend=False, linewidth=1.4, fliersize=3, ax=axes_box[1]
    )
    curr_log_dur = float(np.log1p(prod_dur))
    axes_box[1].axhline(
        curr_log_dur, color=CRIMSON_HIGHLIGHT, linestyle="--", linewidth=2.2,
        label=f"Current Session: {curr_log_dur:.2f} ({prod_dur:.0f}s)"
    )
    axes_box[1].set_title("B. Log(1 + ProductRelated_Duration) by Purchase Outcome", fontweight="bold", pad=16)
    axes_box[1].set_xlabel("")
    axes_box[1].set_ylabel("Log(1 + Duration in Seconds)", labelpad=10)
    axes_box[1].margins(y=0.08)
    legend_below(axes_box[1], ncol=1, offset=-0.13)

    return _fig_to_png_bytes(fig_box)


@st.cache_data(show_spinner=False)
def _eda_fig3_group_png(
    _raw_df: pd.DataFrame, n_rows: int, visitor_type: str, special_day: float, overall_conv: float
) -> bytes:
    fig_grp, (ax_v, ax_s) = plt.subplots(1, 2, figsize=(14.0, 5.6))

    visitor_stats = (
        _raw_df.groupby("VisitorType")["Revenue"]
        .agg(Count="count", Conv_Rate="mean")
        .reindex(VISITOR_LIST)
    )
    visitor_stats["Conv_Rate"] *= 100
    base_v_colors = [PERIWINKLE, PRIMARY, NEUTRAL_BAR]
    v_colors = [ORANGE if v == visitor_type else c for v, c in zip(VISITOR_LIST, base_v_colors)]

    bars_a = ax_v.bar(
        ["Returning Visitor", "New Visitor", "Other"],
        visitor_stats["Conv_Rate"],
        width=0.46,
        color=v_colors,
    )
    ax_v.axhline(
        overall_conv, color=CRIMSON_HIGHLIGHT, linestyle="--", linewidth=1.6,
        label=f"Overall Avg ({overall_conv:.2f}%)"
    )
    clean_v_label = visitor_type.replace("_", " ")
    ax_v.set_title(
        f"A. Conversion Rate by Visitor Type\n(Selected: {clean_v_label})",
        fontsize=15.5, fontweight="bold", pad=14,
    )
    ax_v.set_ylabel("Conversion Rate (%)")
    ax_v.set_ylim(0, max(visitor_stats["Conv_Rate"]) + 8.5)
    legend_below(ax_v, ncol=1, offset=-0.15)

    for bar, (_, row) in zip(bars_a, visitor_stats.iterrows()):
        h = bar.get_height()
        ax_v.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.55,
            f"{h:.1f}%\n(n={int(row['Count']):,})",
            ha="center",
            va="bottom",
            fontsize=13.5,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85),
        )

    sd_group = np.where(_raw_df["SpecialDay"] == 0, "Normal Day\n(SpecialDay = 0)", "Near Special Day\n(SpecialDay > 0)")
    sd_order = ["Normal Day\n(SpecialDay = 0)", "Near Special Day\n(SpecialDay > 0)"]
    special_stats = (
        _raw_df.assign(_SD_Group=sd_group)
        .groupby("_SD_Group")["Revenue"]
        .agg(Count="count", Conv_Rate="mean")
        .reindex(sd_order)
    )
    special_stats["Conv_Rate"] *= 100

    is_near_sd = special_day > 0
    s_colors = [
        ORANGE if not is_near_sd else PERIWINKLE,
        ORANGE if is_near_sd else NEUTRAL_BAR,
    ]
    bars_b = ax_s.bar(special_stats.index, special_stats["Conv_Rate"], width=0.42, color=s_colors)
    ax_s.axhline(
        overall_conv, color=CRIMSON_HIGHLIGHT, linestyle="--", linewidth=1.6,
        label=f"Overall Avg ({overall_conv:.2f}%)"
    )
    curr_sd_tag = "Near Special Day" if is_near_sd else "Normal Day"
    ax_s.set_title(
        f"B. Conversion Rate by Special Day\n(Selected: {curr_sd_tag})",
        fontsize=15.5, fontweight="bold", pad=14,
    )
    ax_s.set_ylabel("Conversion Rate (%)")
    ax_s.set_ylim(0, max(special_stats["Conv_Rate"]) + 7.5)
    legend_below(ax_s, ncol=1, offset=-0.18)

    for bar, (_, row) in zip(bars_b, special_stats.iterrows()):
        h = bar.get_height()
        ax_s.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.55,
            f"{h:.1f}%\n(n={int(row['Count']):,})",
            ha="center",
            va="bottom",
            fontsize=13.5,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85),
        )

    return _fig_to_png_bytes(fig_grp)


@st.cache_data(show_spinner=False)
def _eda_fig4_anom_png(_raw_df: pd.DataFrame, n_rows: int, bounce_rates: float, exit_rates: float) -> bytes:
    fig_anom, ax_anom = plt.subplots(figsize=(12.5, 5.6))
    no_buy = _raw_df[_raw_df["Revenue"] == False]
    buy = _raw_df[_raw_df["Revenue"] == True]
    ceiling_cluster = _raw_df[(_raw_df["BounceRates"] == 0.20) & (_raw_df["ExitRates"] == 0.20)]
    corr_val = float(_raw_df["BounceRates"].corr(_raw_df["ExitRates"]))

    ax_anom.scatter(no_buy["BounceRates"], no_buy["ExitRates"], c=NEUTRAL_BAR, alpha=0.45, s=24, label="No Purchase (0)")
    ax_anom.scatter(buy["BounceRates"], buy["ExitRates"], c=PRIMARY, alpha=0.80, s=32, edgecolors="white", linewidth=0.4, label="Purchase (1)")
    ax_anom.plot([0, 0.20], [0, 0.20], color=MUTED, linestyle="--", linewidth=1.6, label="Theoretical Bound (Exit = Bounce)")

    ax_anom.scatter([0.20], [0.20], s=420, facecolors="none", edgecolors=CRIMSON_HIGHLIGHT, linewidths=2.2, zorder=5)
    ax_anom.annotate(
        f"Anomalous Ceiling Cluster (0.20, 0.20)\nn = {len(ceiling_cluster)} single-page bounces (Purchases = {int(ceiling_cluster['Revenue'].sum())})",
        xy=(0.199, 0.199), xytext=(0.112, 0.165),
        arrowprops=dict(arrowstyle="->", color=CRIMSON_HIGHLIGHT, lw=1.5),
        fontsize=14, fontweight="bold", color="#9A4D0B",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3E3", edgecolor=CRIMSON_HIGHLIGHT, lw=1),
    )
    ax_anom.scatter(
        [bounce_rates], [exit_rates],
        color=CRIMSON_HIGHLIGHT, marker="*", s=420, edgecolors=INK, linewidths=1.3, zorder=10,
        label=f"Current Session ({bounce_rates:.3f}, {exit_rates:.3f})",
    )
    ax_anom.set_title(f"BounceRates vs. ExitRates (Pearson r = {corr_val:.2f})", fontweight="bold", pad=18)
    ax_anom.set_xlabel("BounceRates (Single-Page Exit Ratio)")
    ax_anom.set_ylabel("ExitRates (Session Exit Ratio)")
    ax_anom.set_xlim(-0.006, 0.212)
    ax_anom.set_ylim(-0.006, 0.215)
    legend_below(ax_anom, ncol=4, offset=-0.22)

    return _fig_to_png_bytes(fig_anom)


@st.cache_data(show_spinner=False)
def _eda_fig5_corr_png(_raw_df: pd.DataFrame, n_rows: int) -> bytes:
    corr_matrix = _raw_df[CORR_NUM_COLS].corr(method="pearson")
    corr_matrix = corr_matrix.rename(index={"Revenue_Int": "Revenue"}, columns={"Revenue_Int": "Revenue"})
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap="RdBu_r",
        vmin=-0.4,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 13.7, "weight": "bold"},
        linewidths=1.0,
        linecolor="white",
        cbar_kws={"shrink": 0.80, "label": "Pearson Correlation Coefficient (r)"},
        ax=ax,
    )
    ax.grid(False)
    fig.axes[-1].grid(False)
    ax.set_title(
        f"Pearson Correlation Heatmap of Numerical Features & Purchase Outcome (n = {n_rows:,})",
        fontweight="bold",
        pad=18,
    )
    plt.setp(ax.get_xticklabels(), rotation=32, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    return _fig_to_png_bytes(fig)


@st.cache_data(show_spinner=False)
def _fallback_oof_thresholds(_model, _X_train: pd.DataFrame, _y_train: pd.Series, model_tag: str) -> dict:
    return compute_oof_policy_thresholds(_model, _X_train, _y_train)


def render(assets: dict) -> None:
    uid = "p"

    feature_cols = assets["feature_cols"]
    stats = assets["stats"]
    raw_df = assets["raw_df"]
    dt_model = assets["dt_model"]
    svm_prob_model = assets["svm_prob_model"]

    plugin_models, plugin_errors = discover_dynamic_models(MODELS_DIR, tuple(feature_cols))

    with st.expander("Plain-English Guide: What do these session inputs mean?", expanded=False):
        st.markdown(
            """
            - **PageValues:** An e-commerce score measuring how valuable the pages a visitor viewed are—specifically whether those pages typically lead to checkout. Higher = closer to buying.
            - **Product / Account / Info Pages & Duration:** How many pages of each category the visitor viewed and how many seconds they stayed on them.
            - **BounceRates:** Percentage of visitors who enter on a page and immediately leave without clicking anything else.
            - **ExitRates:** How often a page is the *last* page viewed before closing the website.
            - **SpecialDay Proximity:** Score from `0.0` (normal day) to `1.0` (right on a major shopping holiday like Valentine's Day or Mother's Day).
            - **Technical Metadata (OS / Browser / Region / Traffic):** Anonymized numeric IDs representing the visitor's device environment and traffic source.
            """
        )

    top_left, top_right = st.columns([1.12, 1.0], gap="large")

    with top_left:
        with st.container(border=True):
            st.markdown('<h2 class="sec-title">Session Parameters</h2>', unsafe_allow_html=True)

            available_engines = []
            if svm_prob_model is not None:
                available_engines.append("Linear SVM (Tuned & Calibrated)")
            for plugin_label in plugin_models:
                available_engines.append(plugin_label)
            available_engines.append("Decision Tree (Balanced)")

            active_engine_name = st.selectbox(
                "Active Prediction Engine",
                available_engines,
                index=0,
                key=f"pred_active_engine_{uid}",
            )
            for _err in plugin_errors:
                st.warning(f"Plug-in model skipped — {_err}")
            if active_engine_name in plugin_models:
                st.caption(f"Auto-discovered from `models/{plugin_models[active_engine_name]['filename']}`")

            st.markdown('<div class="group-title">Core Conversion &amp; Exit Signals</div>', unsafe_allow_html=True)
            a1, a2 = st.columns(2, gap="medium")
            with a1:
                field_label("PageValues ($ impact score)")
                page_values = st.number_input("PageValues", min_value=0.0, max_value=400.0, value=12.0, step=1.0, label_visibility="collapsed", key=f"pred_page_values_{uid}")

                field_label("BounceRates (single-page leave %)")
                bounce_rates = st.slider("BounceRates", min_value=0.0, max_value=0.20, value=0.005, step=0.005, format="%.3f", label_visibility="collapsed", key=f"pred_bounce_rates_{uid}")

            with a2:
                field_label("ExitRates (session drop-off %)")
                exit_rates = st.slider("ExitRates", min_value=0.0, max_value=0.20, value=0.045, step=0.005, format="%.3f", label_visibility="collapsed", key=f"pred_exit_rates_{uid}")

                field_label("SpecialDay Proximity")
                special_day = st.slider("SpecialDay", min_value=0.0, max_value=1.0, value=0.0, step=0.2, label_visibility="collapsed", key=f"pred_special_day_{uid}")

            st.markdown('<div class="group-title">Page Depth &amp; Duration</div>', unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3, gap="medium")
            with b1:
                field_label("Product Pages")
                prod_pages = st.number_input("ProductRelated", min_value=0, max_value=700, value=25, step=1, label_visibility="collapsed", key=f"pred_prod_pages_{uid}")

                field_label("Product Duration (s)")
                prod_dur = st.number_input("ProductRelated_Duration", min_value=0.0, max_value=65000.0, value=1400.0, step=30.0, label_visibility="collapsed", key=f"pred_prod_dur_{uid}")

            with b2:
                field_label("Admin Pages")
                admin_pages = st.number_input("Administrative", min_value=0, max_value=30, value=2, step=1, label_visibility="collapsed", key=f"pred_admin_pages_{uid}")

                field_label("Admin Duration (s)")
                admin_dur = st.number_input("Administrative_Duration", min_value=0.0, max_value=3500.0, value=45.0, step=10.0, label_visibility="collapsed", key=f"pred_admin_dur_{uid}")

            with b3:
                field_label("Info Pages")
                info_pages = st.number_input("Informational", min_value=0, max_value=25, value=0, step=1, label_visibility="collapsed", key=f"pred_info_pages_{uid}")

                field_label("Info Duration (s)")
                info_dur = st.number_input("Informational_Duration", min_value=0.0, max_value=2600.0, value=0.0, step=10.0, label_visibility="collapsed", key=f"pred_info_dur_{uid}")

            st.markdown('<div class="group-title">Temporal &amp; Visitor Context</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                field_label("Month")
                month = st.selectbox(
                    "Month",
                    MONTH_LIST,
                    index=MONTH_LIST.index("Oct"),
                    label_visibility="collapsed",
                    key=f"pred_month_{uid}",
                )

            with c2:
                field_label("Visitor Type")
                visitor_type = st.selectbox(
                    "VisitorType",
                    VISITOR_LIST,
                    index=0,
                    label_visibility="collapsed",
                    key=f"pred_visitor_type_{uid}",
                )

            with c3:
                field_label("Day Type")
                weekend = st.checkbox("Visited on Weekend", value=False, key=f"pred_weekend_{uid}")

            OS_LABELS = {
                "2": "OS #2 (Primary · 53.5%)",
                "1": "OS #1 (Secondary · 21.0%)",
                "3": "OS #3 (Common · 20.6%)",
                "4": "OS #4 (Minor · 3.9%)",
                "8": "OS #8 (Rare · 0.6%)",
                "6": "OS #6 (Rare · 0.2%)",
                "7": "OS #7 (Rare · 0.1%)",
                "5": "OS #5 (Rare · <0.1%)",
            }
            BROWSER_LABELS = {
                "2": "Browser #2 (Primary · 64.5%)",
                "1": "Browser #1 (Secondary · 19.9%)",
                "4": "Browser #4 (Common · 6.0%)",
                "5": "Browser #5 (Minor · 3.8%)",
                "6": "Browser #6 (Minor · 1.4%)",
                "10": "Browser #10 (Minor · 1.3%)",
                "8": "Browser #8 (Minor · 1.1%)",
                "3": "Browser #3 (Rare · 0.9%)",
                "13": "Browser #13 (Rare · 0.5%)",
                "7": "Browser #7 (Rare · 0.4%)",
                "12": "Browser #12 (Rare · <0.1%)",
                "11": "Browser #11 (Rare · <0.1%)",
                "9": "Browser #9 (Rare · <0.1%)",
            }
            REGION_LABELS = {
                "1": "Region #1 (Core Market · 39.1%)",
                "3": "Region #3 (Major · 19.6%)",
                "4": "Region #4 (Secondary · 9.6%)",
                "2": "Region #2 (Secondary · 9.2%)",
                "6": "Region #6 (Mid · 6.5%)",
                "7": "Region #7 (Mid · 6.2%)",
                "9": "Region #9 (Minor · 4.1%)",
                "8": "Region #8 (Minor · 3.5%)",
                "5": "Region #5 (Minor · 2.6%)",
            }
            TRAFFIC_LABELS = {
                "2": "Traffic #2 (Top Source · 31.8%)",
                "1": "Traffic #1 (Major · 19.8%)",
                "3": "Traffic #3 (Major · 16.6%)",
                "4": "Traffic #4 (Secondary · 8.7%)",
                "13": "Traffic #13 (Mid · 5.9%)",
                "10": "Traffic #10 (Minor · 3.7%)",
                "6": "Traffic #6 (Minor · 3.6%)",
                "8": "Traffic #8 (Minor · 2.8%)",
                "5": "Traffic #5 (Minor · 2.1%)",
                "11": "Traffic #11 (Minor · 2.0%)",
                "20": "Traffic #20 (Rare · 1.6%)",
            }

            with st.expander("Technical Metadata (Anonymized UCI Codes)"):
                tm1, tm2 = st.columns(2, gap="medium")
                with tm1:
                    os_code = st.selectbox(
                        "Operating System",
                        ["2", "1", "3", "4", "8", "6", "7", "5"],
                        format_func=lambda x: OS_LABELS.get(x, f"OS #{x}"),
                        key=f"pred_os_code_{uid}",
                    )
                    region_code = st.selectbox(
                        "Geographic Region",
                        ["1", "3", "4", "2", "6", "7", "9", "8", "5"],
                        format_func=lambda x: REGION_LABELS.get(x, f"Region #{x}"),
                        key=f"pred_region_code_{uid}",
                    )
                with tm2:
                    browser_code = st.selectbox(
                        "Web Browser",
                        ["2", "1", "4", "5", "6", "10", "8", "3", "13", "7", "12", "11", "9"],
                        format_func=lambda x: BROWSER_LABELS.get(x, f"Browser #{x}"),
                        key=f"pred_browser_code_{uid}",
                    )
                    traffic_code = st.selectbox(
                        "Traffic Source",
                        ["2", "1", "3", "4", "13", "10", "6", "8", "5", "11", "20", "9", "7", "15", "19", "14", "18", "16", "17"],
                        format_func=lambda x: TRAFFIC_LABELS.get(x, f"Traffic #{x} (Rare)"),
                        key=f"pred_traffic_code_{uid}",
                    )

    raw_session = {
        "Administrative": admin_pages, "Administrative_Duration": admin_dur,
        "Informational": info_pages, "Informational_Duration": info_dur,
        "ProductRelated": prod_pages, "ProductRelated_Duration": prod_dur,
        "BounceRates": bounce_rates, "ExitRates": exit_rates,
        "PageValues": page_values, "SpecialDay": special_day,
        "Month": month, "OperatingSystems": os_code,
        "Browser": browser_code, "Region": region_code,
        "TrafficType": traffic_code, "VisitorType": visitor_type,
        "Weekend": weekend,
    }
    X_ready = preprocess_single_session(raw_session, feature_cols, stats)
    st.session_state["current_session_df"] = X_ready

    X_train = assets["X_train"]
    y_train = assets["y_train"]
    policy_map = assets.get("policy_thresholds", {})

    def _policy_or_fallback(key, model):
        cached = policy_map.get(key)
        if cached:
            return cached
        try:
            return _fallback_oof_thresholds(model, X_train, y_train, key)
        except Exception as exc:
            st.warning(f"Could not derive OOF thresholds ({exc}); using default cutoffs 0.50 / 0.65.")
            return {"t_low": 0.50, "t_high": 0.65, "low_conv": 0.0, "mid_conv": 0.0, "high_conv": 0.0}

    if active_engine_name.startswith("Linear SVM") and svm_prob_model is not None:
        active_prob_model = svm_prob_model
        policy = _policy_or_fallback("svm_cal", svm_prob_model)
    elif active_engine_name in plugin_models:
        plugin_info = plugin_models[active_engine_name]
        active_prob_model = plugin_info["model"]
        policy = _derive_plugin_policy(
            active_prob_model, X_train, y_train, plugin_info["path"], round(os.path.getmtime(plugin_info["path"]), 2)
        )
    else:
        active_prob_model = dt_model
        policy = _policy_or_fallback("dt_bal", dt_model)

    prob_buy = float(active_prob_model.predict_proba(X_ready)[0][1])

    decision_threshold = policy["t_low"]
    t_low = decision_threshold
    t_high = max(policy["t_high"], round(t_low + 0.15, 3))
    pred_class = 1 if prob_buy >= t_low else 0

    with top_right:
        with st.container(border=True):
            st.markdown('<h2 class="sec-title">Prediction &amp; Feature Force Balance Scale</h2>', unsafe_allow_html=True)

            pred_color = PRIMARY if pred_class == 1 else "#D14B3F"
            badge_html = (
                '<span class="badge-true">Revenue = True</span>'
                if pred_class == 1 else
                '<span class="badge-false">Revenue = False</span>'
            )
            st.markdown(f"""
            <div class="pred-card" style="--card-accent: {pred_color};">
                <div class="pred-label">Purchase Probability &amp; Classification ({active_engine_name} | CV Cutoff ≥ {decision_threshold:.3f})</div>
                <div class="pred-row">
                    <span class="pred-prob" style="color:{pred_color};">{prob_buy * 100:.1f}%</span>
                    {badge_html}
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.progress(float(prob_buy))

            st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)

            overall_conv = float(raw_df["Revenue"].mean() * 100)
            scale_info = compute_scale_blocks(
                X_ready=X_ready,
                feature_cols=feature_cols,
                active_prob_model=active_prob_model,
                stats=stats,
                raw_session=raw_session,
                overall_conv=overall_conv,
                X_background=X_train,
            )
            scale_html = build_decision_scale_html(
                scale_info=scale_info,
                threshold=decision_threshold,
                month=month,
                special_day=special_day,
                weekend=weekend,
            )
            components.html(scale_html, height=415, scrolling=False)

            blocks_sorted = sorted(scale_info["blocks"], key=lambda x: x["delta_pct"], reverse=True)
            pos_list = [b for b in blocks_sorted if b["delta_pct"] > 0.5]
            neg_list = [b for b in reversed(blocks_sorted) if b["delta_pct"] < -0.5]

            pos_txt = (
                ", ".join(f"<b>{b['label']} ({b['disp']})</b>" for b in pos_list[:2])
                if pos_list else "no strong positive signals"
            )
            neg_txt = (
                f"offset slightly by {neg_list[0]['label']} (<b>{neg_list[0]['disp']}</b>)"
                if neg_list else "with virtually no negative drag"
            )
            cutoff_verdict = (
                f"clears the <b>{decision_threshold*100:.1f}%</b> purchase cutoff"
                if prob_buy >= decision_threshold else
                f"stays below the <b>{decision_threshold*100:.1f}%</b> purchase cutoff"
            )

            st.markdown(
                f"""
                <div style="background:#F6FAF8; border:1px solid #D3E4DC; border-left:4px solid {PRIMARY};
                            border-radius:14px; padding:22px 28px; margin:10px 0 22px 0; font-size:1.5rem; line-height:1.95; color:{INK};">
                    <b>How to read this scale:</b> Starting from the average-visitor baseline of <b>{scale_info['p_base_pct']:.1f}%</b>,
                    this session is pushed up mainly by {pos_txt}, {neg_txt} — landing at <b>{prob_buy*100:.1f}%</b>,
                    which {cutoff_verdict}.
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown('<div style="height: 6px;"></div>', unsafe_allow_html=True)

            if prob_buy >= t_high:
                tier_cls = "tier-1"
                btn_label = (
                    f"Tier 1 · High-Intent Buyer (≥ {t_high*100:.1f}% | Now: {prob_buy*100:.1f}%)\n"
                    f"Action: Skip promo voucher to protect margin (Natural buy: {policy['high_conv']:.1f}%). [View Proof →]"
                )
            elif prob_buy >= t_low:
                tier_cls = "tier-2"
                btn_label = (
                    f"Tier 2 · Hesitant Zone ({t_low*100:.1f}–{t_high*100:.1f}% | Now: {prob_buy*100:.1f}%)\n"
                    f"Action: Send 5–10% voucher or live chat nudge (Base buy: {policy['mid_conv']:.1f}%). [View Proof →]"
                )
            else:
                tier_cls = "tier-3"
                btn_label = (
                    f"Tier 3 · Low-Intent Browsing (< {t_low*100:.1f}% | Now: {prob_buy*100:.1f}%)\n"
                    f"Action: Withhold discount—negative coupon ROI (Base buy: {policy['low_conv']:.1f}%). [View Proof →]"
                )

            tier_styles = {
                "tier-1": ("#ECFDF5", "#10B981", "#065F46", "#D1FAE5"),
                "tier-2": ("#FFFBEB", "#F59E0B", "#92400E", "#FEF3C7"),
                "tier-3": ("#F1F5F9", "#94A3B8", "#334155", "#E2E8F0"),
            }
            bg_col, border_col, txt_col, hover_col = tier_styles[tier_cls]

            with st.container():
                st.markdown(
                    f"""
                    <span class="policy-tier-anchor" style="display:none;"></span>
                    <style>
                    div[data-testid="stVerticalBlock"]:has(.policy-tier-anchor) button[kind="secondary"] {{
                        background: {bg_col} !important;
                        border: 2px solid {border_col} !important;
                        border-left: 6px solid {border_col} !important;
                        color: {txt_col} !important;
                        text-align: left !important;
                        justify-content: flex-start !important;
                        padding: 22px 26px !important;
                        border-radius: 14px !important;
                        transition: all 0.2s ease !important;
                    }}
                    div[data-testid="stVerticalBlock"]:has(.policy-tier-anchor) button[kind="secondary"] p {{
                        color: {txt_col} !important;
                        font-weight: 700 !important;
                        font-size: 1.5rem !important;
                        line-height: 1.75 !important;
                        text-align: left !important;
                        white-space: pre-line !important;
                    }}
                    div[data-testid="stVerticalBlock"]:has(.policy-tier-anchor) button[kind="secondary"]:hover {{
                        background: {hover_col} !important;
                        transform: translateY(-2px) !important;
                        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08) !important;
                    }}
                    </style>
                    """,
                    unsafe_allow_html=True,
                )

                if st.button(btn_label, key=f"open_voucher_lab_btn_{uid}", use_container_width=True):
                    st.session_state["active_lab"] = "voucher"
                    st.rerun()

    st.markdown('<div style="height: 22px;"></div>', unsafe_allow_html=True)
    st.markdown(
        '<h2 class="sec-title">Exploratory Data Analysis (Figures 1–5)</h2>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"All exploratory benchmarks are computed on the deduplicated dataset (n = {len(raw_df):,}, overall conversion = {raw_df['Revenue'].mean()*100:.2f}%). Click any section to expand."
    )

    overall_conv = float(raw_df["Revenue"].mean() * 100)
    n_rows_raw = len(raw_df)

    jump_key = st.query_params.get("jump", "")
    if jump_key in JUMP_TARGETS:
        st.session_state[f"open_{jump_key}"] = True
        del st.query_params["jump"]
        scroll_to_expander(jump_key)

    st.markdown('<span id="eda-section-1"></span>', unsafe_allow_html=True)
    with st.expander(
        "Figure 1. Monthly Session Volume & Purchase Conversion Rate",
        expanded=st.session_state.get("open_eda_1", False),
    ):
        with st.container(border=True):
            st.image(_eda_fig1_monthly_png(raw_df, n_rows_raw, month, overall_conv), use_container_width=True)

        monthly_summary = (
            raw_df.groupby("Month")["Revenue"]
            .agg(Total="count", Purchases="sum", Rate="mean")
            .reindex(MONTH_LIST)
        )
        monthly_summary["Rate"] *= 100
        sel_m_rate = float(monthly_summary.loc[month, "Rate"])
        sel_m_tot = int(monthly_summary.loc[month, "Total"])
        m_diff = sel_m_rate - overall_conv
        m_dir = "above" if m_diff >= 0 else "below"

        render_eda_note(
            "What This Chart Shows:",
            [
                f"<b>Selected Month (<code>{month}</code>):</b> Recorded <b>{sel_m_tot:,}</b> sessions with a <b>{sel_m_rate:.1f}%</b> conversion rate (<b>{abs(m_diff):.1f} pp {m_dir}</b> the {overall_conv:.2f}% storewide baseline).",
                f"<b>Traffic vs. Efficiency Divergence (May vs. Nov):</b> May attracts the highest traffic (<b>{int(monthly_summary.loc['May', 'Total']):,}</b> sessions) but converts at only <b>{monthly_summary.loc['May', 'Rate']:.1f}%</b>, whereas November combines heavy traffic (<b>{int(monthly_summary.loc['Nov', 'Total']):,}</b>) with peak conversion (<b>{monthly_summary.loc['Nov', 'Rate']:.1f}%</b>) before dropping to <b>{monthly_summary.loc['Dec', 'Rate']:.1f}%</b> in December.",
            ],
        )

    with st.expander(
        "Figure 2. Log(1 + PageValues) & ProductRelated_Duration by Purchase Outcome",
        expanded=False,
    ):
        with st.container(border=True):
            st.image(_eda_fig2_box_png(raw_df, n_rows_raw, float(page_values), float(prod_dur)), use_container_width=True)

        curr_log_pv = float(np.log1p(page_values))
        med_pv_buy = float(raw_df.loc[raw_df["Revenue"] == True, "Log_PageValues"].median())
        med_dur_buy = float(raw_df.loc[raw_df["Revenue"] == True, "ProductRelated_Duration"].median())
        med_dur_nobuy = float(raw_df.loc[raw_df["Revenue"] == False, "ProductRelated_Duration"].median())
        nb_zero_share = float((raw_df.loc[raw_df["Revenue"] == False, "PageValues"] == 0).mean() * 100)

        pv_status = (
            f"sits <b>above</b> the buyer median (<b>{med_pv_buy:.2f}</b>), signaling strong checkout momentum"
            if curr_log_pv >= med_pv_buy else
            f"sits <b>below</b> the buyer median (<b>{med_pv_buy:.2f}</b>)—raise <code>PageValues</code> to simulate checkout-linked page views"
        )
        dur_status = (
            f"exceeds the buyer median (<b>{med_dur_buy:,.0f}s</b>)"
            if prod_dur >= med_dur_buy else
            f"is shorter than the buyer median (<b>{med_dur_buy:,.0f}s</b>)"
        )

        render_eda_note(
            "What This Chart Shows:",
            [
                f"<b>Your Current Session Readout:</b> Your dashed crimson line in Panel A (<code>Log_PageValues = {curr_log_pv:.2f}</code>) {pv_status}; in Panel B, your product duration (<b>{prod_dur:,.0f}s</b>) {dur_status}.",
                f"<b>Historical Distribution (Panel A &amp; B):</b> <b>{nb_zero_share:.0f}%</b> of non-buyers stay flat at <code>0.0</code> <code>PageValues</code> (vs. buyer median <b>{med_pv_buy:.2f}</b>), while buyers spend roughly twice as long browsing products (median <b>{med_dur_buy:,.0f}s</b> vs. <b>{med_dur_nobuy:,.0f}s</b>).",
            ],
        )

    st.markdown('<span id="eda-section-3"></span>', unsafe_allow_html=True)
    with st.expander(
        "Figure 3. Purchase Conversion Rate by Visitor Type & Special Day Proximity",
        expanded=st.session_state.get("open_eda_3", False),
    ):
        with st.container(border=True):
            st.image(
                _eda_fig3_group_png(raw_df, n_rows_raw, visitor_type, float(special_day), overall_conv),
                use_container_width=True,
            )

        visitor_stats = (
            raw_df.groupby("VisitorType")["Revenue"]
            .agg(Count="count", Conv_Rate="mean")
            .reindex(VISITOR_LIST)
        )
        visitor_stats["Conv_Rate"] *= 100

        sd_group = np.where(raw_df["SpecialDay"] == 0, "Normal", "Near")
        sd_stats = (
            raw_df.assign(_SD=sd_group)
            .groupby("_SD")["Revenue"]
            .agg(Count="count", Conv_Rate="mean")
        )
        sd_stats["Conv_Rate"] *= 100

        sel_v_rate = float(visitor_stats.loc[visitor_type, "Conv_Rate"])
        sel_v_cnt = int(visitor_stats.loc[visitor_type, "Count"])

        render_eda_note(
            "What This Chart Shows:",
            [
                f"<b>Visitor Segment (Panel A — Selected <code>{visitor_type}</code>: {sel_v_rate:.1f}%, n = {sel_v_cnt:,}):</b> <code>New_Visitor</code> sessions convert at <b>{visitor_stats.loc['New_Visitor', 'Conv_Rate']:.1f}%</b> (n = {int(visitor_stats.loc['New_Visitor', 'Count']):,}), outperforming <code>Returning_Visitor</code> at <b>{visitor_stats.loc['Returning_Visitor', 'Conv_Rate']:.1f}%</b> (n = {int(visitor_stats.loc['Returning_Visitor', 'Count']):,}).",
                f"<b>Special Day Proximity (Panel B):</b> Normal shopping days (<code>SpecialDay = 0</code>, n = {int(sd_stats.loc['Normal', 'Count']):,}) convert at <b>{sd_stats.loc['Normal', 'Conv_Rate']:.1f}%</b>, whereas sessions near special holidays (<code>SpecialDay &gt; 0</code>, n = {int(sd_stats.loc['Near', 'Count']):,}) drop sharply to <b>{sd_stats.loc['Near', 'Conv_Rate']:.1f}%</b> due to gift window-shopping.",
            ],
        )

    with st.expander(
        "Figure 4. Anomalous Observations in BounceRates vs. ExitRates",
        expanded=False,
    ):
        with st.container(border=True):
            st.image(_eda_fig4_anom_png(raw_df, n_rows_raw, float(bounce_rates), float(exit_rates)), use_container_width=True)

        ceiling_cluster = raw_df[(raw_df["BounceRates"] == 0.20) & (raw_df["ExitRates"] == 0.20)]
        corr_val = float(raw_df["BounceRates"].corr(raw_df["ExitRates"]))

        if exit_rates <= 0.05 and bounce_rates <= 0.02:
            zone_desc = "falls inside the <b>bottom-left high-conversion zone</b> (low bounce &amp; low exit risk)"
        elif exit_rates >= 0.15:
            zone_desc = "sits in the <b>high drop-off zone</b> near the upper-right ceiling, pulling predictions toward abandonment"
        else:
            zone_desc = "sits in the <b>mid-range friction zone</b>, dampening purchase probability"

        render_eda_note(
            "What This Chart Shows:",
            [
                f"<b>Your Star Marker Position ({bounce_rates:.3f}, {exit_rates:.3f}):</b> Currently {zone_desc}.",
                f"<b>Ceiling Cluster &amp; Log Artifacts:</b> <code>BounceRates</code> and <code>ExitRates</code> correlate strongly at <b>r = {corr_val:.2f}</b>. An upper-right cluster of <b>n = {len(ceiling_cluster):,}</b> single-page bounces is capped at the tracker's <b>0.20</b> ceiling (including <b>{int(ceiling_cluster['Revenue'].sum())} rare one-click buyers</b>), alongside minor server-rounding points slightly below the <code>Exit = Bounce</code> bound.",
            ],
        )

    with st.expander(
        f"Figure 5. Numerical Feature Correlation Heatmap (n = {n_rows_raw:,})",
        expanded=False,
    ):
        with st.container(border=True):
            st.image(_eda_fig5_corr_png(raw_df, n_rows_raw), use_container_width=True)

        corr_rev = raw_df[CORR_NUM_COLS].corr(method="pearson")["Revenue_Int"]
        r_pv = float(corr_rev["PageValues"])
        r_er = float(corr_rev["ExitRates"])
        r_be = float(raw_df["BounceRates"].corr(raw_df["ExitRates"]))

        render_eda_note(
            "What This Chart Shows:",
            [
                f"<b>Strongest Target Drivers:</b> <code>PageValues</code> exhibits the strongest positive correlation with <code>Revenue</code> (<b>r = {r_pv:+.2f}</b>), whereas <code>ExitRates</code> (<b>r = {r_er:+.2f}</b>) and <code>BounceRates</code> (<b>r = {corr_rev['BounceRates']:+.2f}</b>) show the strongest negative correlations.",
                f"<b>Multicollinearity Justification:</b> <code>BounceRates</code> and <code>ExitRates</code> correlate at <b>r = {r_be:.2f}</b>, and page view counts correlate tightly with their corresponding durations—motivating our engineered <code>Total_Pages</code> and <code>Total_Duration</code> features.",
            ],
        )