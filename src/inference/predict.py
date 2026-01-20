# predict.py
import pandas as pd
import joblib
import os

# -------------------------------
# Absolute paths
# -------------------------------
X_test_path = r"C:\Users\dhurv\OneDrive\Desktop\crop-disease-outbreak-prediction\data\processed\X_test.csv"
model_path = r"C:\Users\dhurv\OneDrive\Desktop\crop-disease-outbreak-prediction\models\random_forest_model.pkl"
output_path = r"C:\Users\dhurv\OneDrive\Desktop\crop-disease-outbreak-prediction\data\processed\predictions.csv"

# -------------------------------
# Load test data
# -------------------------------
X_test = pd.read_csv(X_test_path)
print(f"X_test loaded. Shape: {X_test.shape}")

# -------------------------------
# Load model
# -------------------------------
model = joblib.load(model_path)
print(f"Model loaded: {os.path.basename(model_path)}")

# -------------------------------
# Make predictions
# -------------------------------
y_pred = model.predict(X_test)
print(f"Predictions made. Sample:\n{y_pred[:10]}")

# -------------------------------
# Save predictions
# -------------------------------
pred_df = pd.DataFrame({
    "district": X_test.get("district", range(len(y_pred))),
    "year": X_test.get("year", range(len(y_pred))),
    "predicted_outbreak_risk": y_pred
})

pred_df.to_csv(output_path, index=False)
print(f"Predictions saved to: {output_path}")
