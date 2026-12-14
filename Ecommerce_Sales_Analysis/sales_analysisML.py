import pandas as pd
import numpy as np
df = pd.read_csv("cleaned_ecommerce_sales.csv")
df["Order_Date"] = pd.to_datetime(df["Order_Date"])
df["Ship_Date"] = pd.to_datetime(df["Ship_Date"])


# 1. Sales Prediction – Linear Regression
# Question: Write a Python program using Linear Regression to predict Sales_INR.
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

X = df[["Unit_Price_INR", "Quantity", "Discount"]]
y = df["Sales_INR"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predicted Sales:", y_pred[:5])
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


# Purpose: Predict sales based on product price, quantity and discount.
# 2. Profit Prediction – Random Forest Regressor
# Question: Write a Python program to predict Profit_INR using Random Forest Regressor.
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

X = df[["Unit_Price_INR", "Quantity", "Discount", "Sales_INR"]]
y = df["Profit_INR"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predicted Profit:", y_pred[:5])
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


# Purpose: Estimate the profit generated from transactions.

# Note: Check whether Sales_INR is used directly to calculate Profit_INR. If so, this can introduce target leakage.
# 3. Customer Segmentation – K-Means Clustering
# Question: Write a Python program to group customers based on purchasing behaviour using K-Means.

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

customer_data = df.groupby("Customer_ID").agg(
    Total_Spending=("Sales_INR", "sum"),
    Purchase_Frequency=("Order_ID", "nunique"),
    Average_Order_Value=("Sales_INR", "mean")
).reset_index()

X = customer_data[
    ["Total_Spending", "Purchase_Frequency", "Average_Order_Value"]
]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = KMeans(n_clusters=3, random_state=42, n_init=10)

customer_data["Customer_Segment"] = model.fit_predict(X_scaled)

print(customer_data.head(10))

# Purpose: Identify different customer groups.

# Example:
# - Cluster 0: High-value customers.
# - Cluster 1: Regular customers.
# - Cluster 2: Low-spending customers.
# 4. Order Status Classification – Random Forest Classifier
# Question: Write a Python program to predict Order_Status using Random Forest Classifier.
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

X = df[
    ["Customer_Age", "Gender", "Category",
     "Quantity", "Payment_Method", "Region"]
]

y = df["Order_Status"]

categorical = X.select_dtypes(include="object").columns
numerical = X.select_dtypes(exclude="object").columns

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
], remainder="passthrough")

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100, random_state=42
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Purpose: Classify orders into delivered, cancelled, returned, etc.
# 5. Shipping Delay Prediction – Logistic Regression
# Question: Write a Python program to predict whether an order will experience a shipping delay.

df["Delivery_Delay"] = np.where(
    df["Shipping_Days"] > 5, 1, 0
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

X = df[["Region", "Payment_Method", "Category"]]

y = df["Delivery_Delay"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     X.select_dtypes(include="object").columns)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# Purpose: Identify orders that may experience shipping delays.
# 6. Product Demand Prediction – Random Forest Regressor
# Question: Write a Python program to predict product demand based on historical order quantities.
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

product_data = df.groupby(
    ["Product_ID", "Order_Date"]
)["Quantity"].sum().reset_index()

product_data = product_data.sort_values(
    ["Product_ID", "Order_Date"]
)

product_data["Previous_Demand"] = (
    product_data.groupby("Product_ID")["Quantity"].shift(1)
)

product_data["Previous_2_Demand"] = (
    product_data.groupby("Product_ID")["Quantity"].shift(2)
)

product_data = product_data.dropna()

X = product_data[["Previous_Demand", "Previous_2_Demand"]]
y = product_data["Quantity"]

split = int(len(product_data) * 0.8)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predicted Demand:", y_pred[:5])
print("MAE:", mean_absolute_error(y_test, y_pred))


# Purpose: Estimate future product demand using previous demand information.

# For a proper forecasting evaluation, split chronologically within each product rather than randomly mixing products and dates.
# 7. Customer Churn Prediction – Logistic Regression
# Question: Write a Python program to identify customers who are likely to stop purchasing.
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

reference_date = df["Order_Date"].max()

customer_data = df.groupby("Customer_ID").agg(
    Last_Purchase=("Order_Date", "max"),
    Total_Spending=("Sales_INR", "sum"),
    Purchase_Frequency=("Order_ID", "nunique")
).reset_index()

customer_data["Days_Inactive"] = (
    reference_date - customer_data["Last_Purchase"]
).dt.days

customer_data["Churn"] = np.where(
    customer_data["Days_Inactive"] > 90, 1, 0
)

X = customer_data[
    ["Total_Spending", "Purchase_Frequency"]
]

y = customer_data["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))


# Purpose: Identify inactive customers.

# Note: This is a simplified demonstration. A real churn model needs historical customer snapshots, with churn labels defined using a future observation period.
# 8. Discount Impact Prediction – Linear Regression
# Question: Write a Python program to analyse how discounts affect sales and profitability

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

X = df[["Discount"]]

y = df["Profit_INR"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predicted Profit:", y_pred[:5])

print("Coefficient:", model.coef_)

print("R2 Score:", r2_score(y_test, y_pred))


# Purpose: Understand the relationship between discounts and profitability.
# 9. Anomaly Detection – Isolation Forest
# Question: Write a Python program to identify unusual transactions using Isolation Forest.

from sklearn.ensemble import IsolationForest

X = df[
    ["Sales_INR", "Profit_INR", "Quantity", "Discount"]
]

model = IsolationForest(
    contamination=0.05,
    random_state=42
)

df["Anomaly"] = model.fit_predict(X)

df["Anomaly"] = df["Anomaly"].map({
    1: "Normal",
    -1: "Anomaly"
})

print(df[["Order_ID", "Sales_INR", "Profit_INR", "Anomaly"]].head(20))

print("\nAnomaly Count:")
print(df["Anomaly"].value_counts())

# Purpose: Identify unusual transactions and potentially suspicious sales patterns.
# 10. Model Evaluation – Regression and Classification
# Question: Write a Python program to evaluate Machine Learning models using appropriate evaluation metrics.
# A. Regression Evaluation

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

y_actual = [1000, 2000, 3000, 4000, 5000]

y_predicted = [1100, 1900, 3100, 3900, 4800]

print("MAE:", mean_absolute_error(y_actual, y_predicted))

print("MSE:", mean_squared_error(y_actual, y_predicted))

print("RMSE:", np.sqrt(mean_squared_error(y_actual, y_predicted)))

print("R2 Score:", r2_score(y_actual, y_predicted))

# B. Classification Evaluation
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

y_actual = [1, 0, 1, 1, 0, 1]

y_predicted = [1, 0, 1, 0, 0, 1]

print("Accuracy:", accuracy_score(y_actual, y_predicted))

print("Precision:", precision_score(y_actual, y_predicted))

print("Recall:", recall_score(y_actual, y_predicted))

print("F1 Score:", f1_score(y_actual, y_predicted))

print("Confusion Matrix:\n", confusion_matrix(y_actual, y_predicted))

print(classification_report(y_actual, y_predicted))


# Purpose: Measure how accurately a Machine Learning model makes predictions.