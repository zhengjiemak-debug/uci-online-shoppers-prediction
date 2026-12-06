import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

# 0. Load raw dataset
df = pd.read_csv('data/raw/online_shoppers_intention.csv')

print("=== BEFORE CLEANING ===")
print(f"Total rows: {len(df)} | Exact duplicates: {df.duplicated().sum()}")
print("Month counts (before):\n", df['Month'].value_counts().to_dict())
print("VisitorType counts (before):\n", df['VisitorType'].value_counts().to_dict())

# ==========================================
# STEP 1: DATA CLEANING & TYPE STANDARDIZATION
# ==========================================

# 1.1 Remove 125 exact duplicate rows & reset index
df_clean = df.drop_duplicates().reset_index(drop=True)

# 1.2 Adapted string cleaning on text columns (strip edge & inner extra spaces)
text_cols = ['Month', 'VisitorType']
for col in text_cols:
    df_clean[col] = (df_clean[col]
                     .str.strip()
                     .str.replace(r"\s+", " ", regex=True))

# 1.3 Standardize boolean columns to integer (0 / 1)
df_clean['Weekend'] = df_clean['Weekend'].astype(int)
df_clean['Revenue'] = df_clean['Revenue'].astype(int)

# 1.4 Cast nominal integer codes to string so they are treated strictly as categories
nominal_cols = ['OperatingSystems', 'Browser', 'Region', 'TrafficType']
for col in nominal_cols:
    df_clean[col] = df_clean[col].astype(str)

print("\n=== AFTER CLEANING ===")
print(f"Total rows: {len(df_clean)} (Removed {len(df) - len(df_clean)} duplicates) | Remaining duplicates: {df_clean.duplicated().sum()}")
print("Month counts (after):\n", df_clean['Month'].value_counts().to_dict())
print("VisitorType counts (after):\n", df_clean['VisitorType'].value_counts().to_dict())
print(f"Revenue distribution (after):\n{df_clean['Revenue'].value_counts(normalize=True).round(4)}")

# ==========================================
# STEP 2: DATA ISOLATION (SPLIT FIRST)
# ==========================================
X = df_clean.drop(columns=['Revenue'])
y = df_clean['Revenue']

# 1. Split first (with stratify=y for imbalanced classes & random_state=42 for reproducibility)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n=== STEP 2: DATA ISOLATION (TRAIN-TEST SPLIT) ===")
print(f"X_train shape: {X_train.shape} | y_train positive rate: {y_train.mean():.4f}")
print(f"X_test shape:  {X_test.shape}  | y_test positive rate:  {y_test.mean():.4f}")

# ==========================================
# STEP 3: ENCODING 
# ==========================================

categorical_cols = [
    'Month', 'VisitorType', 
    'OperatingSystems', 'Browser', 'Region', 'TrafficType'
]

print("=== BEFORE ENCODING ===")
print(f"X_train shape: {X_train.shape} | X_test shape: {X_test.shape}")
print(f"Columns to encode ({len(categorical_cols)}): {categorical_cols}")

X_train_encoded = pd.get_dummies(X_train, columns=categorical_cols, dtype=int)

X_test_encoded = pd.get_dummies(X_test, columns=categorical_cols, dtype=int)
X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)

print("\n=== AFTER ENCODING ===")
print(f"X_train_encoded shape: {X_train_encoded.shape}")
print(f"X_test_encoded shape:  {X_test_encoded.shape}")
print(f"Column alignment check (Train == Test): {list(X_train_encoded.columns) == list(X_test_encoded.columns)}")

new_encoded_cols = [c for c in X_train_encoded.columns if c.startswith(('Month_', 'VisitorType_'))]
print("\nSample encoded columns (first 3 rows):")
print(X_train_encoded[new_encoded_cols].head(3))

# ==========================================
# STEP 4: FEATURE SCALING
# ==========================================

X_train_scaled = X_train_encoded.copy()
X_test_scaled = X_test_encoded.copy()

skewed_cols = [
    'Administrative', 'Administrative_Duration',
    'Informational', 'Informational_Duration',
    'ProductRelated', 'ProductRelated_Duration',
    'BounceRates', 'ExitRates', 'PageValues'
]
bounded_cols = ['SpecialDay']

print("=== BEFORE SCALING (TRAIN SET) ===")
print(X_train_scaled[['ProductRelated_Duration', 'BounceRates', 'PageValues']].describe().loc[['min', '50%', 'max']].round(4))

train_log = np.log1p(X_train_scaled[skewed_cols])
test_log = np.log1p(X_test_scaled[skewed_cols])

train_median = train_log.median()
train_iqr = train_log.quantile(0.75) - train_log.quantile(0.25)
train_iqr_safe = train_iqr.replace(0, 1.0)

X_train_scaled[skewed_cols] = (train_log - train_median) / train_iqr_safe
X_test_scaled[skewed_cols] = (test_log - train_median) / train_iqr_safe

#scaling formula
train_min = X_train_scaled[bounded_cols].min()
train_max = X_train_scaled[bounded_cols].max()

X_train_scaled[bounded_cols] = (X_train_scaled[bounded_cols] - train_min) / (train_max - train_min)
X_test_scaled[bounded_cols] = (X_test_scaled[bounded_cols] - train_min) / (train_max - train_min)

print("\n=== AFTER SCALING (TRAIN SET) ===")
print(X_train_scaled[['ProductRelated_Duration', 'BounceRates', 'PageValues']].describe().loc[['min', '50%', 'max']].round(4))

print("\n=== AFTER SCALING (TEST SET) ===")
print(X_test_scaled[['ProductRelated_Duration', 'BounceRates', 'PageValues']].describe().loc[['min', '50%', 'max']].round(4))
print(f"\nMissing values check -> Train: {X_train_scaled.isna().sum().sum()} | Test: {X_test_scaled.isna().sum().sum()}")

# ==========================================
# STEP 5: FEATURE INTEGRATION (INTERACTION TERMS)
# ==========================================
print("\n=== BEFORE INTEGRATION ===")
print(f"X_train_scaled shape: {X_train_scaled.shape} | X_test_scaled shape: {X_test_scaled.shape}")

train_int = pd.DataFrame(index=X_train_encoded.index)
test_int = pd.DataFrame(index=X_test_encoded.index)

for src, dst in [(X_train_encoded, train_int), (X_test_encoded, test_int)]:
    dst['Total_Pages'] = (
        src['Administrative'] + src['Informational'] + src['ProductRelated']
    )
    dst['Total_Duration'] = (
        src['Administrative_Duration']
        + src['Informational_Duration']
        + src['ProductRelated_Duration']
    )
    dst['Product_Duration_Ratio'] = src['ProductRelated_Duration'] / (
        dst['Total_Duration'] + 1e-5
    )

sum_cols = ['Total_Pages', 'Total_Duration']
train_sum_log = np.log1p(train_int[sum_cols])
test_sum_log = np.log1p(test_int[sum_cols])

sum_median = train_sum_log.median()
sum_iqr_safe = (train_sum_log.quantile(0.75) - train_sum_log.quantile(0.25)).replace(0, 1.0)

X_train_scaled[sum_cols] = (train_sum_log - sum_median) / sum_iqr_safe
X_test_scaled[sum_cols] = (test_sum_log - sum_median) / sum_iqr_safe

ratio_min = train_int['Product_Duration_Ratio'].min()
ratio_max = train_int['Product_Duration_Ratio'].max()

X_train_scaled['Product_Duration_Ratio'] = (train_int['Product_Duration_Ratio'] - ratio_min) / (ratio_max - ratio_min)
X_test_scaled['Product_Duration_Ratio'] = (test_int['Product_Duration_Ratio'] - ratio_min) / (ratio_max - ratio_min)

print("\n=== AFTER INTEGRATION ===")
print(f"X_train_scaled shape: {X_train_scaled.shape} | X_test_scaled shape: {X_test_scaled.shape}")
print(f"Final NaN check -> Train: {X_train_scaled.isna().sum().sum()} | Test: {X_test_scaled.isna().sum().sum()}")
print("\nSample integrated features (scaled, first 3 rows):")
print(X_train_scaled[['Total_Pages', 'Total_Duration', 'Product_Duration_Ratio']].head(3).round(4))

# ==========================================
# STEP 6: EXPORT PROCESSED DATASETS
# ==========================================
os.makedirs('data/processed', exist_ok=True)
X_train_scaled.to_csv('data/processed/X_train.csv', index=False)
X_test_scaled.to_csv('data/processed/X_test.csv', index=False)
y_train.to_csv('data/processed/y_train.csv', index=False)
y_test.to_csv('data/processed/y_test.csv', index=False)
print("\nAll 4 processed files saved to 'data/processed/'.")