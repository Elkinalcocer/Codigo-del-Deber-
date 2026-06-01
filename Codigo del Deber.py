Python
# =====================================================================
# LINEAR REGRESSION IMPLEMENTATION FOR ELECTRICITY CONSUMPTION PREDICTION
# =====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. SIMULATING REALISTIC DATASET (100 Days of Logs)
np.random.seed(42)
n_days = 100

# Simulate ambient temperature (ranging between 15°C and 35°C)
temperature = np.random.uniform(15, 35, size=n_days)

# Simulate consumption in kWh. Higher temperature implies higher AC usage, thus more power consumption.
# We add Gaussian noise to simulate real-world unpredictable variations.
consumption_kwh = 5.2 * temperature + np.random.normal(10, 15, size=n_days)

# Create the Pandas DataFrame
df = pd.DataFrame({
    'Temperature_C': temperature,
    'Consumo_kWh': consumption_kwh
})

print("=== FIRST 5 RECORDS OF THE HOUSEHOLD HISTORY ===")
print(df.head())

# 2. FEATURE SELECTION AND DATA SPLIT (80% Training, 20% Testing)
X = df[['Temperature_C']] # Independent feature
y = df['Consumo_kWh']     # Dependent target variable

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. INITIALIZING AND TRAINING THE AI MODEL
model = LinearRegression()
model.fit(X_train, y_train)

print("\n[Success] The algorithm has learned the relationship between temperature and consumption!")

# 4. EXTRACTING MATHEMATICAL PARAMETERS LEARNED BY THE MODEL
intercept = model.intercept_
slope = model.coef_[0]

print(f"\nCalculated AI Formula: Consumption = {intercept:.2f} + ({slope:.2f} * Temperature)")

# 5. PREDICTION AND PERFORMANCE EVALUATION
y_pred = model.predict(X_test)

# Evaluation Metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n=== MODEL PERFORMANCE EVALUATION ===")
print(f"Coefficient of Determination (R²): {r2:.4f} (Measures overall variance accuracy)")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} kWh (Average margin of error)")

# 6. GRAPHICAL VISUALIZATION FOR PRESENTATION PURPOSES
plt.figure(figsize=(10, 6), dpi=100)
plt.scatter(X_train, y_train, color='blue', alpha=0.5, label='Historical Training Data')
plt.scatter(X_test, y_test, color='green', alpha=0.8, label='Validation Test Data (Actual)')
plt.plot(X_test, y_pred, color='red', linewidth=2.5, label='AI Regression Prediction Line')
plt.title('Residential Electricity Consumption Prediction vs. Ambient Temperature', fontsize=12)
plt.xlabel('Ambient Temperature (°C)', fontsize=10)
plt.ylabel('Electricity Consumption (kWh)', fontsize=10)
plt.legend()
plt.grid(True, linestyle='--')
plt.show()
