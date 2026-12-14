
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("dataset/ecommerce_sales.csv")

print("Original dataset shape:", df.shape)

# 2. Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# 3. Check duplicate records
print("\nDuplicate rows:", df.duplicated().sum())

# 4. Remove duplicate rows
df = df.drop_duplicates()

# 5. Convert date columns to datetime
df["Order_Date"] = pd.to_datetime(
    df["Order_Date"], errors="coerce"
)

df["Ship_Date"] = pd.to_datetime(
    df["Ship_Date"], errors="coerce"
)

# 6. Check invalid values
print("\nInvalid quantity records:",
      (df["Quantity"] <= 0).sum())

print("Invalid price records:",
      (df["Unit_Price_INR"] < 0).sum())

print("Invalid sales records:",
      (df["Sales_INR"] < 0).sum())

# 7. Remove rows with missing essential values
required_columns = [
    "Order_ID",
    "Order_Date",
    "Product_Name",
    "Quantity",
    "Unit_Price_INR",
    "Sales_INR"
]

df = df.dropna(subset=required_columns)

# 8. Remove invalid quantities and prices
df = df[
    (df["Quantity"] > 0) &
    (df["Unit_Price_INR"] >= 0) &
    (df["Sales_INR"] >= 0)
].copy()

# 9. Check remaining missing values
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# 10. Display cleaned data
print("\nCleaned dataset shape:", df.shape)
print(df.head())

# 11. Visualize missing values
plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values After Cleaning")
plt.tight_layout()
plt.show()

# 12. Save cleaned dataset
df.to_csv("dataset/cleaned_ecommerce_sales.csv",
          index=False)

print("\nCleaned dataset saved successfully!")
