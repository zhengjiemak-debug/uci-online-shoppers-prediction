import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/raw/online_shoppers_intention.csv").drop_duplicates().reset_index(drop=True)
df["Revenue"] = df["Revenue"].astype(int)

num_cols = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Revenue",
]

corr_matrix = df[num_cols].corr(method="pearson")

mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

sns.set_theme(style="white")
fig, ax = plt.subplots(figsize=(11.5, 9.0))

sns.heatmap(
    corr_matrix,
    mask=mask,
    cmap="RdBu_r",
    vmin=-0.4,
    vmax=1.0,
    center=0.0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 9.5, "weight": "bold"},
    linewidths=0.8,
    linecolor="white",
    cbar_kws={"shrink": 0.80, "label": "Pearson Correlation Coefficient (r)"},
    ax=ax,
)

ax.set_title(
    "Figure 5: Pearson Correlation Heatmap of Numerical Features & Purchase Outcome (n = 12,205)",
    fontsize=12.5,
    fontweight="bold",
    pad=16,
)
plt.xticks(rotation=35, ha="right", fontsize=10)
plt.yticks(rotation=0, fontsize=10)

plt.tight_layout()
os.makedirs("reports/figures", exist_ok=True)
plt.savefig("reports/figures/fig5_correlation_heatmap.png", dpi=300)
plt.show()
print("Saved correlation heatmap to reports/figures/fig5_correlation_heatmap.png!")