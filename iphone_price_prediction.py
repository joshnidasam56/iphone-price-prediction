import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("iphone_price_data.csv")
print("Dataset Loaded Successfully\n")
print(data.head())

# Encode categorical columns
model_encoder = LabelEncoder()
condition_encoder = LabelEncoder()

data["Model"] = model_encoder.fit_transform(data["Model"])
data["Condition"] = condition_encoder.fit_transform(data["Condition"])

# Features and target
X = data.drop("Price", axis=1)
y = data["Price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(random_state=42)
}

# Train and evaluate models
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n{name}")
    print("MAE:", mean_absolute_error(y_test, predictions))
    print("MSE:", mean_squared_error(y_test, predictions))
    print("R2 Score:", r2_score(y_test, predictions))

# Predict price for new iPhone
sample_data = pd.DataFrame({
    "Model": [model_encoder.transform(["iPhone 13"])[0]],
    "StorageGB": [128],
    "ReleaseYear": [2021],
    "Condition": [condition_encoder.transform(["New"])[0]],
    "BatteryHealth": [100]
})

rf_model = models["Random Forest"]
predicted_price = rf_model.predict(sample_data)

print("\nPredicted Price for iPhone 13:", int(predicted_price[0]), "INR")
