import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error

# 1. Load the dataset
# We use 'data/energy.csv' because the terminal is at the project root
data = pd.read_csv('data/energy.csv', parse_dates=['Datetime'], index_col='Datetime')

# 2. Preprocessing
# Resample to hourly intervals and fill missing values
data = data.resample('h').mean()
data = data.ffill()

# 3. Feature Engineering
# Extract hour and day so the AI learns human routines
data['hour'] = data.index.hour
data['day'] = data.index.dayofweek

# 4. Prepare Data for Training
X = data[['hour', 'day']]
y = data['Energy']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Build and Train the Neural Network (MLP)
model = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=500)
model.fit(X_train, y_train)

# 6. Evaluation
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"Model Training Complete. Mean Absolute Error: {mae}")

# 7. Save the Model
# This creates the .pkl file in your models folder
joblib.dump(model, 'models/energy_forecast_model.pkl')
print("Model saved successfully in models/ folder.")