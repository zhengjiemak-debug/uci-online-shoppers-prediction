import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/raw/online_shoppers_intention.csv')
df_clean = df.drop_duplicates().reset_index(drop=True)

no_buy = df_clean[df_clean['Revenue'] == False]
buy = df_clean[df_clean['Revenue'] == True]

ceiling_cluster = df_clean[(df_clean['BounceRates'] == 0.20) & (df_clean['ExitRates'] == 0.20)]
corr_val = df_clean['BounceRates'].corr(df_clean['ExitRates'])

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(8.5, 6))

ax.scatter(
    no_buy['BounceRates'], no_buy['ExitRates'],
    c='#95a5a6', alpha=0.35, s=22, label='No Purchase (0)'
)
ax.scatter(
    buy['BounceRates'], buy['ExitRates'],
    c='#2ecc71', alpha=0.75, s=28, edgecolors='white', linewidth=0.3, label='Purchase (1)'
)

ax.plot([0, 0.20], [0, 0.20], color='#34495e', linestyle='--', linewidth=1.2, label='Theoretical Bound (Exit = Bounce)')

ax.scatter([0.20], [0.20], s=420, facecolors='none', edgecolors='#e74c3c', linewidths=2.2, zorder=5)
ax.annotate(
    f'Anomalous Ceiling Cluster (0.20, 0.20)\nn = {len(ceiling_cluster)} single-page bounces\n(Purchases = {int(ceiling_cluster["Revenue"].sum())})',
    xy=(0.198, 0.198),
    xytext=(0.115, 0.165),
    arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5),
    fontsize=9.5,
    fontweight='bold',
    color='#c0392b',
    bbox=dict(boxstyle='round,pad=0.4', facecolor='#fdedec', edgecolor='#e74c3c', lw=1)
)

ax.set_title(f'BounceRates vs. ExitRates (Pearson r = {corr_val:.2f})', fontsize=12.5, fontweight='bold')
ax.set_xlabel('BounceRates (Single-Page Exit Ratio)', fontsize=11)
ax.set_ylabel('ExitRates (Session Exit Ratio)', fontsize=11)
ax.set_xlim(-0.008, 0.215)
ax.set_ylim(-0.008, 0.215)
ax.legend(loc='upper left', frameon=True)

plt.tight_layout()
os.makedirs('reports/figures', exist_ok=True)
plt.savefig('reports/figures/fig4_bounce_exit_anomaly.png', dpi=300)
plt.show()

print(f"Pearson Correlation (Bounce vs Exit): {corr_val:.4f}")
print(f"Total sessions at (0.20, 0.20) ceiling: {len(ceiling_cluster)}")
print(f"Purchases inside (0.20, 0.20) ceiling: {int(ceiling_cluster['Revenue'].sum())}")