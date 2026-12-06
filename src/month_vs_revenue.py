import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/raw/online_shoppers_intention.csv')
df_clean = df.drop_duplicates().reset_index(drop=True)
df_clean['Month'] = df_clean['Month'].str.strip()

month_order = ['Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

monthly_conv = (
    df_clean.groupby('Month')['Revenue']
    .mean()
    .reindex(month_order) * 100
)
overall_conv = df_clean['Revenue'].mean() * 100

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

sns.countplot(
    data=df_clean,
    x='Month',
    hue='Revenue',
    order=month_order,
    palette={False: '#95a5a6', True: '#2ecc71'},
    ax=axes[0]
)
axes[0].set_title('A. Session Volume by Month and Purchase Outcome', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Month', fontsize=11)
axes[0].set_ylabel('Number of Sessions', fontsize=11)
axes[0].legend(title='Purchased (Revenue)', labels=['No (0)', 'Yes (1)'])

bars = axes[1].bar(
    monthly_conv.index,
    monthly_conv.values,
    color=['#e67e22' if m in ['Nov', 'Oct', 'Sep'] else '#3498db' for m in monthly_conv.index],
    edgecolor='none'
)
axes[1].axhline(overall_conv, color='#e74c3c', linestyle='--', linewidth=1.5, label=f'Overall Avg ({overall_conv:.2f}%)')
axes[1].set_title('B. Monthly Purchase Conversion Rate (%)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Month', fontsize=11)
axes[1].set_ylabel('Conversion Rate (%)', fontsize=11)
axes[1].set_ylim(0, max(monthly_conv.values) + 5)
axes[1].legend()

for bar in bars:
    height = bar.get_height()
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.6,
        f'{height:.1f}%',
        ha='center',
        va='bottom',
        fontsize=9.5,
        fontweight='bold'
    )

plt.tight_layout()
os.makedirs('reports/figures', exist_ok=True)
plt.savefig('reports/figures/fig1_monthly_bar.png', dpi=300)
plt.show()

summary = df_clean.groupby('Month')['Revenue'].agg(Total_Sessions='count', Purchases='sum', Conversion_Rate='mean').reindex(month_order)
summary['Conversion_Rate'] = (summary['Conversion_Rate'] * 100).round(2)
print(summary)