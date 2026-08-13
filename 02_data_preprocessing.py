import pandas as pd

INPUT_PATH = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT_PATH = "dataset/processed_churn.csv"

df = pd.read_csv(INPUT_PATH)

df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

df = pd.get_dummies(df, drop_first=True)

df.to_csv(OUTPUT_PATH, index=False)

print("Preprocessing completed successfully.")
print("Processed dataset shape:", df.shape)
print("Saved to:", OUTPUT_PATH)
