import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "dataset/processed_churn.csv"

df = pd.read_csv(DATA_PATH)

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train_scaled, y_train)

decision_tree = DecisionTreeClassifier(random_state=42)
decision_tree.fit(X_train, y_train)

random_forest = RandomForestClassifier(
    n_estimators=200, random_state=42
)
random_forest.fit(X_train, y_train)

joblib.dump(logistic_model, "logistic_model.pkl")
joblib.dump(decision_tree, "decision_tree_model.pkl")
joblib.dump(random_forest, "random_forest_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "feature_names.pkl")

print("All models trained successfully.")
print("Saved Logistic Regression, Decision Tree and Random Forest models.")
