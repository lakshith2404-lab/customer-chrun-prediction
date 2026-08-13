import pandas as pd
import joblib

model = joblib.load("random_forest_model.pkl")
feature_names = joblib.load("feature_names.pkl")

customer = pd.DataFrame(0, index=[0], columns=feature_names)

customer["tenure"] = 5
customer["MonthlyCharges"] = 90
customer["TotalCharges"] = 450

prediction = model.predict(customer)[0]
probability = model.predict_proba(customer)[0][1]

if prediction == 1:
    result = "Customer is likely to churn"
else:
    result = "Customer is likely to stay"

print("Prediction:", result)
print("Churn Probability:", round(probability * 100, 2), "%")
