import pandas as pd
import matplotlib.pyplot as plt

print("Program started")

df = pd.read_excel("Delinquency_prediction_dataset.xlsx")

print("Excel file loaded successfully")

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Shape ---")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n--- Dataset Information ---")
df.info()

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Duplicate Records ---")
print("Number of duplicates:", df.duplicated().sum())

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Delinquent Account Distribution ---")
print(df["Delinquent_Account"].value_counts())
print("\n--- Missing Data Percentage ---")

missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100

missing_table = pd.DataFrame({
    "Missing_Count": missing,
    "Missing_Percentage": missing_percent
})

print(missing_table[missing_table["Missing_Count"] > 0])
print("\n--- Delinquency Rate by Missing Income ---")

print(
    df.groupby(df["Income"].isnull())["Delinquent_Account"]
      .mean()
)
print("\n--- Delinquency Rate by Missing Loan Balance ---")

print(
    df.groupby(df["Loan_Balance"].isnull())["Delinquent_Account"]
      .mean()
)
print("\n--- Delinquency Rate by Missing Credit Score ---")

print(
    df.groupby(df["Credit_Score"].isnull())["Delinquent_Account"]
      .mean()
)
print("\n--- Missing Value Imputation ---")

df_clean = df.copy()

# Median imputation for numerical columns
df_clean["Income"] = df_clean["Income"].fillna(df_clean["Income"].median())
df_clean["Credit_Score"] = df_clean["Credit_Score"].fillna(df_clean["Credit_Score"].median())
df_clean["Loan_Balance"] = df_clean["Loan_Balance"].fillna(df_clean["Loan_Balance"].median())

print("Missing values after imputation:")
print(df_clean.isnull().sum())


print("\n--- Delinquency Rate by Missed Payments ---")

print(
    df_clean.groupby("Missed_Payments")["Delinquent_Account"]
    .mean()
)


print("\n--- Delinquency Rate by Employment Status ---")

print(
    df_clean.groupby("Employment_Status")["Delinquent_Account"]
    .mean()
)


print("\n--- Delinquency Rate by Credit Card Type ---")

print(
    df_clean.groupby("Credit_Card_Type")["Delinquent_Account"]
    .mean()
)


print("\n--- Average Financial Characteristics by Delinquency ---")

print(
    df_clean.groupby("Delinquent_Account")[
        ["Credit_Score",
         "Credit_Utilization",
         "Missed_Payments",
         "Loan_Balance",
         "Debt_to_Income_Ratio"]
    ].mean()
)
print("\n--- Correlation with Delinquent Account ---")

numeric_columns = [
    "Age",
    "Income",
    "Credit_Score",
    "Credit_Utilization",
    "Missed_Payments",
    "Loan_Balance",
    "Debt_to_Income_Ratio",
    "Account_Tenure"
]

correlation = df_clean[numeric_columns + ["Delinquent_Account"]].corr()

print(
    correlation["Delinquent_Account"]
    .sort_values(ascending=False)
)
print("\n--- Payment History Distribution ---")

for month in ["Month_1", "Month_2", "Month_3", "Month_4", "Month_5", "Month_6"]:
    print(f"\n{month}")
    print(df_clean[month].value_counts())
   
print("\n----- Correlation Heatmap ---")

import seaborn as sns

numeric_columns = [
    "Age",
    "Income",
    "Credit_Score",
    "Credit_Utilization",
    "Missed_Payments",
    "Loan_Balance",
    "Debt_to_Income_Ratio",
    "Account_Tenure",
    "Delinquent_Account"
]

correlation_matrix = df_clean[numeric_columns].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("Figure_7_Correlation_Heatmap.png")

plt.show()