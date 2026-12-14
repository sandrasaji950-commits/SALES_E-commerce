
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set graph style
sns.set_theme(style="whitegrid")

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_ecommerce_sales.csv")

# Convert date column
df["Order_Date"] = pd.to_datetime(df["Order_Date"])

# ---------------------------------
# 1. Monthly Sales Trend
# ---------------------------------
df["Month"] = df["Order_Date"].dt.to_period("M").astype(str)

monthly_sales = df.groupby("Month")["Sales_INR"].sum()

plt.figure(figsize=(12, 5))
plt.plot(monthly_sales.index, monthly_sales.values, marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales (INR)")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# ---------------------------------
# 2. Top 10 Products by Sales
# ---------------------------------
top_products = (
    df.groupby("Product_Name")["Sales_INR"]
    .sum()
    .nlargest(10)
    .sort_values()
)

plt.figure(figsize=(10, 6))
top_products.plot(kind="barh")
plt.title("Top 10 Products by Sales")
plt.xlabel("Total Sales (INR)")
plt.ylabel("Product")
plt.tight_layout()
plt.show()

# ---------------------------------
# 3. Sales by Region
# ---------------------------------
region_sales = (
    df.groupby("Region")["Sales_INR"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(8, 5))
region_sales.plot(kind="bar")
plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Total Sales (INR)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# ---------------------------------
# 4. Profit by Category
# ---------------------------------
category_profit = (
    df.groupby("Category")["Profit_INR"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(9, 5))
sns.barplot(
    x=category_profit.index,
    y=category_profit.values
)
plt.title("Profit by Product Category")
plt.xlabel("Category")
plt.ylabel("Total Profit (INR)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# ---------------------------------
# 5. Correlation Heatmap
# ---------------------------------
numeric_columns = [
    "Unit_Price_INR",
    "Quantity",
    "Discount",
    "Sales_INR",
    "Profit_INR",
    "Customer_Age",
    "Shipping_Days"
]

correlation = df[numeric_columns].corr()

plt.figure(figsize=(10, 7))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Sales Dataset Correlation Heatmap")
plt.tight_layout()
plt.show()

# ---------------------------------
# 6. Print Business Insights
# ---------------------------------
print("\nTOTAL SALES:", round(df["Sales_INR"].sum(), 2))
print("TOTAL PROFIT:", round(df["Profit_INR"].sum(), 2))

print("\nTOP 5 PRODUCTS:")
print(
    df.groupby("Product_Name")["Sales_INR"]
    .sum()
    .nlargest(5)
)

print("\nSALES BY REGION:")
print(region_sales)

print("\nPROFIT BY CATEGORY:")
print(category_profit)

print("\nEDA COMPLETED SUCCESSFULLY!")
