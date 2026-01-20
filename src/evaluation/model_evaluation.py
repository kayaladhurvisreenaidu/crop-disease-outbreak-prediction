import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

X_test = pd.read_csv(r"C:\Users\dhurv\OneDrive\Desktop\crop-disease-outbreak-prediction\data\processed\X_test.csv")
y_test = pd.read_csv(r"C:\Users\dhurv\OneDrive\Desktop\crop-disease-outbreak-prediction\data\processed\y_test.csv")
model = joblib.load(r"C:\Users\dhurv\OneDrive\Desktop\crop-disease-outbreak-prediction\models\random_forest_model.pkl")

# Make predictions
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}\n")
print("Classification Report:\n")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

importances = model.feature_importances_
features = X_test.columns

fi_df = pd.DataFrame({'feature': features, 'importance': importances}).sort_values(by='importance', ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x='importance', y='feature', data=fi_df, palette='viridis')
plt.title("Feature Importances")
plt.show()

pred_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
sns.countplot(x='Predicted', data=pred_df, palette='Set2')
plt.title("Predicted Class Distribution")
plt.show()
