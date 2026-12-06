import pandas as pd

df = pd.read_csv('data/raw/online_shoppers_intention.csv')

# Print data type
print("--- Data Tye---")
print(df.dtypes)

print("\n--- Print first 3 data ---")
print(df.head(3))

print("\n--- 2. Missing Values  ---")
#bool series logic, use for to loop
for col in df.columns:
    bool_series = pd.isnull(df[col])
    missing_data = df[bool_series]
    print(f"{col}\t{len(missing_data)}")

print("\nMonth :", df['Month'].unique())
print("VisitorType :", df['VisitorType'].unique())

print("\n--- 3. Duplicates ---")

duplicates = df[df.duplicated()]
print(f"Duplicate value: {len(duplicates)}")
print("\nFirst 5 duplicate value:")
print(duplicates.head(5))

print("\n--- 4. Implausible & Outlier Values (IQR Outliers & Logical Anomaly Check) ---")
true_num_cols = [
    'Administrative', 'Administrative_Duration',
    'Informational', 'Informational_Duration',
    'ProductRelated', 'ProductRelated_Duration',
    'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay'
]

print("Feature\tMin\tMedian\tMean\tMax\tSkewness\tIQR_Outliers")
for col in true_num_cols:
    # Calculate IQR bounds
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    
    # Print with tab-separation for easy pasting into tables
    print(f"{col}\t{df[col].min():.2f}\t{df[col].median():.2f}\t{df[col].mean():.2f}\t{df[col].max():.2f}\t{df[col].skew():.2f}\t{len(outliers)}")

# Check for logical anomalies (Implausible Values)
print("\nTotal negative values:", (df[true_num_cols] < 0).sum().sum())
print("Administrative > 0 but Duration == 0:", len(df[(df['Administrative'] > 0) & (df['Administrative_Duration'] == 0)]))
print("Informational > 0 but Duration == 0:", len(df[(df['Informational'] > 0) & (df['Informational_Duration'] == 0)]))
print("ProductRelated > 0 but Duration == 0:", len(df[(df['ProductRelated'] > 0) & (df['ProductRelated_Duration'] == 0)]))