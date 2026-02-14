
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import pickle

# Step 1: Load the dataset
data = pd.read_csv("house_predicit.csv")
print("Data Loaded Successfully!\n")
print(data.head())

# Step 2: Preprocessing
# Drop rows with missing target values
data = data.dropna(subset=['SalePrice'])

# Fill missing numerical values
data.fillna(data.mean(), inplace=True)

# Convert categorical variables using one-hot encoding
data = pd.get_dummies(data, drop_first=True)

# Step 3: Split data
X = data.drop('SalePrice', axis=1)
y = data['SalePrice']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\nData split completed!")

# Step 4: Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("\nModel training completed!")

# Step 5: Evaluate
y_pred = model.predict(X_test)
print("\n--- Evaluation Results ---")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 6: Visualization
plt.scatter(y_test, y_pred, color='blue')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()

# Step 7: Save the model
with open('house_price_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\nModel saved successfully as 'house_price_model.pkl'!")
