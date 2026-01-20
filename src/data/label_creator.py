import pandas as pd

# -----------------------------
# 1. Load preprocessed dataset
# -----------------------------
df = pd.read_csv("../../data/processed/merged_data.csv")

print("Loaded data shape:", df.shape)

# -----------------------------
# 2. Ensure numeric columns
# -----------------------------
numeric_cols = [
    'temperature',
    'humidity',
    'wind_speed',
    'soil_moisture',
    'total_production'
]

df[numeric_cols] = df[numeric_cols].apply(
    lambda x: pd.to_numeric(x, errors='coerce')
)

df[numeric_cols] = df[numeric_cols].fillna(
    df[numeric_cols].median()
)

# -----------------------------
# 3. Aggregate to district-year
# -----------------------------
df = df.groupby(['district', 'year'], as_index=False)[numeric_cols].mean()

print("After aggregation shape:", df.shape)

# -----------------------------
# 4. Create composite risk score
# -----------------------------
df['risk_score'] = (
    0.30 * df['temperature'].rank(pct=True) +
    0.30 * df['humidity'].rank(pct=True) +
    0.20 * df['soil_moisture'].rank(pct=True) +
    0.20 * (1 - df['total_production'].rank(pct=True))
)

# -----------------------------
# 5. Quantile-based labeling
# -----------------------------
low_q = df['risk_score'].quantile(0.33)
high_q = df['risk_score'].quantile(0.66)

def label_risk(score):
    if score >= high_q:
        return "High"
    elif score >= low_q:
        return "Medium"
    else:
        return "Low"

df['outbreak_risk'] = df['risk_score'].apply(label_risk)

df.drop(columns=['risk_score'], inplace=True)

# -----------------------------
# 6. Label distribution check
# -----------------------------
print("\nOutbreak risk distribution:")
print(df['outbreak_risk'].value_counts())

# -----------------------------
# 7. Save labeled dataset
# -----------------------------
df.to_csv("../../data/processed/final_dataset.csv", index=False)

print("\nSaved final dataset to data/processed/final_dataset.csv")