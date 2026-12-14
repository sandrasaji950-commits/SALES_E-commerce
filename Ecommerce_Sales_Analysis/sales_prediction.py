
import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load the cleaned dataset
df = pd.read_csv("dataset/cleaned_ecommerce_sales.csv")

print("Dataset loaded successfully!")
print(df.head())


# 2. Select input features and target
features = [
    "Category",
    "Unit_Price_INR",
    "Quantity",
    "Discount",
    "Region"
]

X = df[features]
y = df["Sales_INR"]


# 3. Encode categorical columns
categorical_features = ["Category", "Region"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "category_encoder",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# 4. Create the Random Forest model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# 5. Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 6. Train the model
print("\nTraining the model...")
model.fit(X_train, y_train)

print("Model training completed!")


# 7. Predict sales for test data
y_pred = model.predict(X_test)


# 8. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")


# 9. Compare actual and predicted sales
comparison = pd.DataFrame({
    "Actual_Sales": y_test.values[:10],
    "Predicted_Sales": y_pred[:10].round(2)
})

print("\n--- Actual vs Predicted Sales (First 10) ---")
print(comparison)


# 10. Plot actual vs predicted sales
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.xlabel("Actual Sales (INR)")
plt.ylabel("Predicted Sales (INR)")
plt.title("Actual vs Predicted Sales")

# Reference line
min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.tight_layout()
plt.show()


# 11. Predict sales for all dataset rows
df["Predicted_Sales"] = model.predict(df[features])


# 12. Calculate predicted sales by category
category_sales = (
    df.groupby("Category")["Predicted_Sales"]
    .sum()
    .sort_values(ascending=False)
)

print("\n--- Predicted Sales by Category ---")
print(category_sales.round(2))


# 13. Plot predicted sales pie chart
plt.figure(figsize=(9, 8))

plt.pie(
    category_sales,
    labels=category_sales.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Predicted Sales Percentage by Category")
plt.axis("equal")
plt.tight_layout()
plt.show()


# 14. Save the trained model
os.makedirs("outputs", exist_ok=True)

joblib.dump(model, "outputs/sales_prediction_model.pkl")

print("\nModel saved successfully!")
print("Location: outputs/sales_prediction_model.pkl")


