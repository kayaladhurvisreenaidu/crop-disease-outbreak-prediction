import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# -----------------------------
# 1. Load engineered datasets
# -----------------------------
X_train = pd.read_csv("../../data/processed/X_train.csv")
X_test = pd.read_csv("../../data/processed/X_test.csv")
y_train = pd.read_csv("../../data/processed/y_train.csv").values.ravel()
y_test = pd.read_csv("../../data/processed/y_test.csv").values.ravel()

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)

# -----------------------------
# 2. Train Random Forest
# -----------------------------
rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    random_state=42,
    class_weight='balanced'  # balances prediction for all classes
)

rf_model.fit(X_train, y_train)

# -----------------------------
# 3. Predictions
# -----------------------------
y_pred = rf_model.predict(X_test)

# -----------------------------
# 4. Evaluation
# -----------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 5. Feature importance
# -----------------------------
importances = rf_model.feature_importances_
features = X_train.columns
fi_df = pd.DataFrame({'feature': features, 'importance': importances}).sort_values(by='importance', ascending=False)
print("\nFeature Importances:\n", fi_df)

# -----------------------------
# 6. Save model
# -----------------------------
joblib.dump(rf_model, "../../models/random_forest_model.pkl")
print("\nRandom Forest model saved to models/random_forest_model.pkl")