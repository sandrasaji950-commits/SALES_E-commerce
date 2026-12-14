
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/ecommerce_sales.csv")

# Display first 5 rows
print(df.head())

# Dataset information
print("\nDataset Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())

# Calculate total sales and profit
print("\nTotal Sales:", df["Sales_INR"].sum())
print("Total Profit:", df["Profit_INR"].sum())

# 1. Bar Chart - Sales by Category
category_sales = df.groupby("Category")["Sales_INR"].sum()

plt.figure(figsize=(9, 5))
category_sales.plot(kind="bar")
plt.title("Total Sales by Product Category")
plt.xlabel("Category")
plt.ylabel("Sales (INR)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 2. Line Chart - Monthly Sales Trend
df["Order_Date"] = pd.to_datetime(df["Order_Date"])

monthly_sales = (
    df.groupby(df["Order_Date"].dt.to_period("M"))["Sales_INR"]
    .sum()
)

plt.figure(figsize=(12, 5))
monthly_sales.index = monthly_sales.index.astype(str)
plt.plot(monthly_sales.index, monthly_sales.values, marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales (INR)")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# 3. Pie Chart - Order Status
status_counts = df["Order_Status"].value_counts()

plt.figure(figsize=(7, 7))
plt.pie(
    status_counts,
    labels=status_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Order Status Distribution")
plt.show()

# 4. Scatter Plot - Quantity vs Sales
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df.sample(2000, random_state=42),
    x="Quantity",
    y="Sales_INR",
    hue="Category"
)
plt.title("Quantity vs Sales by Category")
plt.tight_layout()
plt.show()

print("\nAll graphs displayed successfully!")
