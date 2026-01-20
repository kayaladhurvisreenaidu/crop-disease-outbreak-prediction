import pandas as pd
from sklearn.model_selection import train_test_split

# 1️⃣ Load final processed dataset
df = pd.read_csv("../../data/processed/final_dataset.csv")

# 2️⃣ Select features (exclude total_production to avoid leakage)
FEATURES = ['temperature', 'humidity', 'wind_speed', 'soil_moisture']
X = df[FEATURES].copy()
y = df['outbreak_risk']

# 3️⃣ --- ADD FEATURE ENGINEERING HERE ---
# Interaction features
X['temp_humidity'] = X['temperature'] * X['humidity']
X['soil_wind'] = X['soil_moisture'] * X['wind_speed']

# Optional: seasonal encoding if you have month info
# X['month'] = pd.to_datetime(df['year'], format='%Y').dt.month

# 4️⃣ Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 5️⃣ Save for model training
X_train.to_csv("../../data/processed/X_train.csv", index=False)
X_test.to_csv("../../data/processed/X_test.csv", index=False)
y_train.to_csv("../../data/processed/y_train.csv", index=False)
y_test.to_csv("../../data/processed/y_test.csv", index=False)

print("Feature engineering complete. Saved X_train, X_test, y_train, y_test to data/processed/")