import pandas as pd
import numpy as np

# -----------------------------
# 1. Load merged dataset
# -----------------------------
df = pd.read_csv("../../data/processed/merged_data.csv")

print("Initial shape:", df.shape)
print(df.columns)

# -----------------------------
# 2. Keep only required columns
# -----------------------------
cols = [
    'district',
    'year',
    'temperature',
    'humidity',
    'wind_speed',
    'soil_moisture',
    'total_production'
]

df = df[cols]

# -----------------------------
# 3. Convert to numeric safely
# -----------------------------
numeric_cols = [
    'temperature',
    'humidity',
    'wind_speed',
    'soil_moisture',
    'total_production'
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# -----------------------------
# 4. Handle missing values
# -----------------------------
for col in numeric_cols:
    df[col].fillna(df[col].median(), inplace=True)

# -----------------------------
# 5. Aggregate to district-year level
# -----------------------------
df = df.groupby(['district', 'year'], as_index=False).mean()

print("After aggregation shape:", df.shape)

# -----------------------------
# 6. Create outbreak risk labels
# -----------------------------
t_q = df['temperature'].quantile(0.75)
h_q = df['humidity'].quantile(0.75)
s_q = df['soil_moisture'].quantile(0.75)
p_q = df['total_production'].quantile(0.25)

def assign_risk(row):
    score = 0
    score += row['temperature'] > t_q
    score += row['humidity'] > h_q
    score += row['soil_moisture'] > s_q
    score += row['total_production'] < p_q

    if score >= 3:
        return "High"
    elif score == 2:
        return "Medium"
    else:
        return "Low"

df['outbreak_risk'] = df.apply(assign_risk, axis=1)

# -----------------------------
# 7. Check label distribution
# -----------------------------
print("\nOutbreak risk distribution:")
print(df['outbreak_risk'].value_counts())

# -----------------------------
# 8. Save final dataset
# -----------------------------
df.to_csv("../../data/processed/final_dataset.csv", index=False)

print("\nFinal dataset saved to data/processed/final_dataset.csv")
