
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# DATA CLEANING AND STRUCTURAL VALIDATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = BASE_DIR / "visualizations"

for folder in [DATA_DIR, OUTPUT_DIR, CHART_DIR]:
    folder.mkdir(exist_ok=True)

print("=" * 55)
print("CUSTOMER DATA CLEANING AND VALIDATION PROJECT")
print("=" * 55)

# 1. CREATE RAW CUSTOMER DATASET

data = {
    "Customer_ID": [101, 102, 103, 104, 105, 106, 107, 108, 108, 109],
    "Name": ["Arun", "Rahul", "Priya", "Meena", "John",
             "Sara", "Kumar", "David", "David", "Anu"],
    "Age": [22, 25, np.nan, 30, 28, 24, 35, 29, 29, 26],
    "City": ["Chennai", "chennai", "Madurai", "MADURAI",
             "Coimbatore", "Chennai", "Trichy", "Nagercoil",
             "Nagercoil", "Madurai"],
    "Gender": ["Male", "M", "Female", "F", "Male",
               "Female", "M", "Male", "Male", "F"],
    "Purchase_Amount": [1500, 2000, 1800, np.nan, 2500,
                        1200, 3000, 2200, 2200, 1700],
    "Join_Date": ["2026-01-10", "10/02/2026", "2026-03-15",
                  "15-04-2026", "2026-05-20", "2026-06-10",
                  "2026-07-01", "2026-08-15", "2026-08-15",
                  "2026-09-05"]
}

df = pd.DataFrame(data)

df.to_csv(DATA_DIR / "raw_customer_data.csv", index=False)

print("\n1. RAW DATASET CREATED")
print("Original records:", len(df))

# 2. IDENTIFY DATA QUALITY ISSUES

missing_before = int(df.isnull().sum().sum())
duplicates_before = int(df.duplicated().sum())

print("\n2. DATA QUALITY CHECK")
print("Missing values:", missing_before)
print("Duplicate records:", duplicates_before)

# 3. REMOVE DUPLICATE CUSTOMERS

df = df.drop_duplicates(subset="Customer_ID", keep="first").copy()

# 4. HANDLE MISSING VALUES

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Purchase_Amount"] = df["Purchase_Amount"].fillna(
    df["Purchase_Amount"].median()
)

# 5. STANDARDIZE CITY NAMES

df["City"] = df["City"].str.strip().str.title()

# 6. STANDARDIZE GENDER VALUES

df["Gender"] = (
    df["Gender"]
    .str.strip()
    .str.lower()
    .replace({
        "m": "Male",
        "male": "Male",
        "f": "Female",
        "female": "Female"
    })
)

# 7. STANDARDIZE DATE FORMATS

df["Join_Date"] = pd.to_datetime(
    df["Join_Date"],
    format="mixed",
    dayfirst=False,
    errors="coerce"
)

# 8. STRUCTURAL VALIDATION

validation_results = {
    "Total Records": len(df),
    "Duplicate Customer IDs": int(df["Customer_ID"].duplicated().sum()),
    "Missing Values": int(df.isnull().sum().sum()),
    "Invalid Age Records": int(
        ((df["Age"] < 0) | (df["Age"] > 120)).sum()
    ),
    "Invalid Purchase Amounts": int(
        (df["Purchase_Amount"] < 0).sum()
    ),
    "Invalid Dates": int(df["Join_Date"].isnull().sum()),
    "Data Types Valid": all(
        [
            pd.api.types.is_numeric_dtype(df["Customer_ID"]),
            pd.api.types.is_numeric_dtype(df["Age"]),
            pd.api.types.is_numeric_dtype(df["Purchase_Amount"]),
            pd.api.types.is_datetime64_any_dtype(df["Join_Date"])
        ]
    )
}

print("\n3. STRUCTURAL VALIDATION RESULTS")

for key, value in validation_results.items():
    print(f"{key}: {value}")

# 9. SAVE CLEANED DATASET

df.to_csv(OUTPUT_DIR / "cleaned_customer_data.csv", index=False)

# 10. GENERATE VALIDATION REPORT

with open(OUTPUT_DIR / "validation_report.txt", "w") as file:
    file.write("CUSTOMER DATA CLEANING VALIDATION REPORT\n")
    file.write("=" * 45 + "\n\n")
    file.write(f"Original Records: {len(data['Customer_ID'])}\n")
    file.write(f"Records After Cleaning: {len(df)}\n")
    file.write(f"Missing Values Before: {missing_before}\n")
    file.write(f"Duplicate Records Before: {duplicates_before}\n\n")

    for key, value in validation_results.items():
        file.write(f"{key}: {value}\n")

    file.write("\nCleaning process completed successfully.")

# 11. GENERATE VISUALIZATIONS

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(
    ["Before Cleaning", "After Cleaning"],
    [missing_before, int(df.isnull().sum().sum())]
)
axes[0].set_title("Missing Values Comparison")
axes[0].set_ylabel("Number of Missing Values")

axes[1].bar(
    ["Before Cleaning", "After Cleaning"],
    [duplicates_before, int(df.duplicated().sum())]
)
axes[1].set_title("Duplicate Records Comparison")
axes[1].set_ylabel("Number of Duplicate Records")

plt.tight_layout()
plt.savefig(CHART_DIR / "data_quality_comparison.png", dpi=300)
plt.close()

# City-wise customer distribution

plt.figure(figsize=(9, 5))
df["City"].value_counts().plot(kind="bar")
plt.title("Customer Distribution by City")
plt.xlabel("City")
plt.ylabel("Number of Customers")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(CHART_DIR / "customer_city_distribution.png", dpi=300)
plt.close()

# 12. FINAL SUMMARY

print("\n4. PROJECT OUTPUTS")
print("Raw dataset: datasets/raw_customer_data.csv")
print("Cleaned dataset: outputs/cleaned_customer_data.csv")
print("Validation report: outputs/validation_report.txt")
print("Charts: visualizations/")

print("\nFINAL CLEANED DATASET")
print(df.to_string(index=False))

print("\n" + "=" * 55)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 55)
