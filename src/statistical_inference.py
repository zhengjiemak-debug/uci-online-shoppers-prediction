import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, norm

df = pd.read_csv('data/raw/online_shoppers_intention.csv').drop_duplicates().copy()
df['Month'] = df['Month'].astype(str).str.strip()
df['Revenue_Int'] = df['Revenue'].astype(int)

df['SpecialDay_Group'] = np.where(df['SpecialDay'] > 0, 'Near Special Day (>0)', 'Normal Day (=0)')
df['Weekend_Group'] = np.where(df['Weekend'], 'Weekend (True)', 'Weekday (False)')

def wilson_ci(successes, n, z=1.96):
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half_width = (z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return max(0.0, center - half_width), min(1.0, center + half_width)

def run_chi2_analysis(data, group_col, target_col='Revenue_Int'):
    ct = pd.crosstab(data[group_col], data[target_col])
    chi2, p_val, dof, _ = chi2_contingency(ct)
    n = ct.values.sum()
    k = min(ct.shape)
    cramers_v = np.sqrt(chi2 / (n * (k - 1)))
    return ct, chi2, p_val, dof, cramers_v

print("=================================================================")
print("TASK 5: STATISTICAL INFERENCE ON TEMPORAL & EVENT CONDITIONS")
print("=================================================================\n")

conditions = [
    ('SpecialDay_Group', '1. Special Day Proximity (Primary Focus)'),
    ('Weekend_Group', '2. Weekend vs. Weekday'),
    ('Month', '3. Seasonality Across Months')
]

for col, title in conditions:
    ct, chi2, p_val, dof, v = run_chi2_analysis(df, col)
    print(f"--- {title} ---")
    print(f"Chi-Square (χ²) = {chi2:.4f} | df = {dof} | p-value = {p_val:.4e} | Cramér's V = {v:.4f}")
    
    summary_rows = []
    for idx in ct.index:
        n_grp = ct.loc[idx].sum()
        conv = ct.loc[idx, 1]
        rate = conv / n_grp
        ci_low, ci_high = wilson_ci(conv, n_grp)
        summary_rows.append({
            'Category': idx,
            'Total (n)': n_grp,
            'Purchases': conv,
            'Conv. Rate (%)': f"{rate*100:.2f}%",
            '95% CI': f"[{ci_low*100:.2f}%, {ci_high*100:.2f}%]"
        })
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print()

n1 = (df['SpecialDay'] == 0).sum()
x1 = df.loc[df['SpecialDay'] == 0, 'Revenue_Int'].sum()
p1 = x1 / n1

n2 = (df['SpecialDay'] > 0).sum()
x2 = df.loc[df['SpecialDay'] > 0, 'Revenue_Int'].sum()
p2 = x2 / n2

diff = p1 - p2
se_diff = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
ci_diff_low, ci_diff_high = diff - 1.96 * se_diff, diff + 1.96 * se_diff

p_pool = (x1 + x2) / (n1 + n2)
z_stat = diff / np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
p_val_z = 2 * (1 - norm.cdf(abs(z_stat)))

print("--- Primary Focus Deep Dive: Normal Day vs. Near Special Day ---")
print(f"Difference in Conversion Rate (p_normal - p_special): {diff*100:.2f} percentage points")
print(f"95% CI of Difference: [{ci_diff_low*100:.2f}%, {ci_diff_high*100:.2f}%]")
print(f"Two-Proportion Z-statistic = {z_stat:.4f}, two-sided p-value = {p_val_z:.4e}\n")

os.makedirs('reports/figures', exist_ok=True)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

groups_a = ['Normal Day\n(SpecialDay=0)', 'Near Special Day\n(SpecialDay>0)', 'Weekday\n(Weekend=False)', 'Weekend\n(Weekend=True)']
counts_a = [
    (df.loc[df['SpecialDay'] == 0, 'Revenue_Int'].sum(), (df['SpecialDay'] == 0).sum()),
    (df.loc[df['SpecialDay'] > 0, 'Revenue_Int'].sum(), (df['SpecialDay'] > 0).sum()),
    (df.loc[~df['Weekend'], 'Revenue_Int'].sum(), (~df['Weekend']).sum()),
    (df.loc[df['Weekend'], 'Revenue_Int'].sum(), df['Weekend'].sum())
]

rates_a, err_low_a, err_high_a = [], [], []
for succ, tot in counts_a:
    r = succ / tot
    lo, hi = wilson_ci(succ, tot)
    rates_a.append(r * 100)
    err_low_a.append((r - lo) * 100)
    err_high_a.append((hi - r) * 100)

colors_a = ['#3498db', '#e67e22', '#5dade2', '#2ecc71']
bars_a = axes[0].bar(groups_a, rates_a, yerr=[err_low_a, err_high_a], capsize=6, color=colors_a, alpha=0.9, edgecolor='black', linewidth=0.6)
axes[0].axhline(df['Revenue_Int'].mean() * 100, color='#e74c3c', linestyle='--', linewidth=1.3, label='Overall Avg (15.63%)')
axes[0].set_title('A. Conversion Rate & 95% CI by Event & Weekend', fontsize=11.5, fontweight='bold')
axes[0].set_ylabel('Conversion Rate (%)', fontsize=10.5)
axes[0].set_ylim(0, 23)
axes[0].legend(loc='upper right')

for bar, r, hi in zip(bars_a, rates_a, err_high_a):
    axes[0].text(bar.get_x() + bar.get_width()/2, r + hi + 0.5, f"{r:.1f}%", ha='center', va='bottom', fontsize=9.5, fontweight='bold')

month_order = ['Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
rates_m, err_low_m, err_high_m = [], [], []
for m in month_order:
    sub = df[df['Month'] == m]['Revenue_Int']
    r = sub.mean()
    lo, hi = wilson_ci(sub.sum(), len(sub))
    rates_m.append(r * 100)
    err_low_m.append((r - lo) * 100)
    err_high_m.append((hi - r) * 100)

axes[1].errorbar(month_order, rates_m, yerr=[err_low_m, err_high_m], fmt='o-', color='#2c3e50', ecolor='#e74c3c', elinewidth=1.8, capsize=4, linewidth=2, markersize=6)
axes[1].axhline(df['Revenue_Int'].mean() * 100, color='#e74c3c', linestyle='--', linewidth=1.3, label='Overall Avg (15.63%)')
axes[1].set_title('B. Monthly Conversion Rate with 95% Confidence Intervals', fontsize=11.5, fontweight='bold')
axes[1].set_ylabel('Conversion Rate (%)', fontsize=10.5)
axes[1].set_xlabel('Month', fontsize=10.5)
axes[1].set_ylim(0, 31)
axes[1].legend(loc='upper left')

plt.tight_layout()
plt.savefig('reports/figures/fig_task5_inference.png', dpi=300)
plt.close()
print("Saved figure to reports/figures/fig_task5_inference.png!")