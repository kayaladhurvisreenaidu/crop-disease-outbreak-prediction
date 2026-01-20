import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# -----------------------------
# 1. Load datasets
# -----------------------------
X_train = pd.read_csv("../../data/processed/X_train.csv")
X_test = pd.read_csv("../../data/processed/X_test.csv")
y_train = pd.read_csv("../../data/processed/y_train.csv").values.ravel()
y_test = pd.read_csv("../../data/processed/y_test.csv").values.ravel()

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)

# -----------------------------
# 2. Train Decision Tree
# -----------------------------
dt_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=6,
    random_state=42
)

dt_model.fit(X_train, y_train)

# -----------------------------
# 3. Predictions
# -----------------------------
y_pred = dt_model.predict(X_test)

# -----------------------------
# 4. Evaluation
# -----------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 5. Save model
# -----------------------------
joblib.dump(dt_model, "../../models/decision_tree_model.pkl")

print("\nDecision Tree model saved to models/decision_tree_model.pkl")