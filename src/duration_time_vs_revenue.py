import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/raw/online_shoppers_intention.csv')
df_clean = df.drop_duplicates().reset_index(drop=True)

df_clean['Outcome'] = df_clean['Revenue'].map({False: 'No Purchase (0)', True: 'Purchase (1)'})

df_clean['Log_PageValues'] = np.log1p(df_clean['PageValues'])
df_clean['Log_Product_Duration'] = np.log1p(df_clean['ProductRelated_Duration'])

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
palette = {'No Purchase (0)': '#95a5a6', 'Purchase (1)': '#2ecc71'}

sns.boxplot(
    data=df_clean,
    x='Outcome',
    y='Log_PageValues',
    hue='Outcome',
    palette=palette,
    width=0.45,
    legend=False,
    ax=axes[0]
)
axes[0].set_title('A. Log(1 + PageValues) by Purchase Outcome', fontsize=12, fontweight='bold')
axes[0].set_xlabel('')
axes[0].set_ylabel('Log(1 + PageValues)', fontsize=11)

sns.boxplot(
    data=df_clean,
    x='Outcome',
    y='Log_Product_Duration',
    hue='Outcome',
    palette=palette,
    width=0.45,
    legend=False,
    ax=axes[1]
)
axes[1].set_title('B. Log(1 + ProductRelated_Duration) by Purchase Outcome', fontsize=12, fontweight='bold')
axes[1].set_xlabel('')
axes[1].set_ylabel('Log(1 + Duration in Seconds)', fontsize=11)

plt.tight_layout()
os.makedirs('reports/figures', exist_ok=True)
plt.savefig('reports/figures/fig2_behavior_boxplot.png', dpi=300)
plt.show()

for col in ['PageValues', 'ProductRelated_Duration']:
    print(f"\n=== Raw Scale Summary: {col} ===")
    stats = df_clean.groupby('Outcome')[col].agg(
        Median='median',
        Q1=lambda s: s.quantile(0.25),
        Q3=lambda s: s.quantile(0.75),
        Mean='mean'
    )
    print(stats.round(2))