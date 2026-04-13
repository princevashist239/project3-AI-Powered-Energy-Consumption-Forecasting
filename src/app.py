from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Updated path: Look inside 'models' folder directly from the project root
model = joblib.load('models/energy_forecast_model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    # Get JSON data from the request
    data = request.get_json()
    
    # Format features for the model
    features = np.array([[data['hour'], data['day']]])
    
    # Get prediction from the loaded AI model
    prediction = model.predict(features)
    
    # Return the result as JSON
    return jsonify({'predicted_energy': float(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True)