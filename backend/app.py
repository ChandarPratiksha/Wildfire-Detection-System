from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os
import random
from datetime import datetime, timedelta

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load the trained model and preprocessing components
model = joblib.load('models/svr_model.pkl')
scaler = joblib.load('models/scaler.pkl')
encoder = joblib.load('models/encoder.pkl')
selected_features = joblib.load('models/selected_features.pkl')

# Load the original dataset for historical matching
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/forest-fires/forestfires.csv"
df = pd.read_csv(url)

# Convert month and day to numerical values for easier comparison
month_map = {
    'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
    'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
}
day_map = {'mon': 1, 'tue': 2, 'wed': 3, 'thu': 4, 'fri': 5, 'sat': 6, 'sun': 7}

df['month_num'] = df['month'].map(month_map)
df['day_num'] = df['day'].map(day_map)

# Helper function to preprocess input data
def preprocess_input(data):
    # Extract month and day
    month = data.get('month', 'jan').lower()
    day = data.get('day', 'mon').lower()
    
    # One-hot encode month and day
    categorical_features = encoder.transform([[month, day]])
    
    # Extract numerical features
    numerical_features = [data.get(feature, 0) for feature in selected_features]
    
    # Combine features
    all_features = np.concatenate([numerical_features, categorical_features[0]])
    
    # Scale features
    scaled_features = scaler.transform([all_features])
    
    return scaled_features

# Helper function to calculate risk score (0-100)
def calculate_risk_score(predicted_area, temp, wind, rh):
    # Base score from predicted area (0-50)
    area_score = min(50, 50 * (predicted_area / 100))
    
    # Temperature factor (0-20)
    temp_factor = min(20, max(0, (temp - 15) * 1.5))
    
    # Wind factor (0-20)
    wind_factor = min(20, max(0, wind * 2.5))
    
    # RH factor (0-10) - lower RH means higher risk
    rh_factor = min(10, max(0, (100 - rh) / 10))
    
    # Total score
    total_score = area_score + temp_factor + wind_factor + rh_factor
    
    return min(100, max(0, total_score))

# Helper function to determine alert level
def get_alert_level(risk_score):
    if risk_score < 25:
        return {"level": "low", "color": "green", "message": "Low fire risk. Normal monitoring."}
    elif risk_score < 50:
        return {"level": "moderate", "color": "yellow", "message": "Moderate fire risk. Increased vigilance advised."}
    elif risk_score < 75:
        return {"level": "high", "color": "orange", "message": "High fire risk. Prepare resources for potential response."}
    else:
        return {"level": "extreme", "color": "red", "message": "Extreme fire risk. Immediate precautionary measures required."}

# Endpoint for prediction
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    
    if not data:
        return jsonify({"error": "No input data provided"}), 400
    
    try:
        # Preprocess input
        processed_input = preprocess_input(data)
        
        # Make prediction
        log_prediction = model.predict(processed_input)[0]
        
        # Convert from log scale
        predicted_area = np.exp(log_prediction) - 1
        
        return jsonify({
            "predicted_burned_area": float(predicted_area),
            "log_predicted_area": float(log_prediction)
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Endpoint for risk score
@app.route('/risk-score', methods=['POST'])
def risk_score():
    data = request.json
    
    if not data:
        return jsonify({"error": "No input data provided"}), 400
    
    try:
        # Preprocess input
        processed_input = preprocess_input(data)
        
        # Make prediction
        log_prediction = model.predict(processed_input)[0]
        predicted_area = np.exp(log_prediction) - 1
        
        # Calculate risk score
        temp = data.get('temp', 20)
        wind = data.get('wind', 4)
        rh = data.get('RH', 50)
        
        score = calculate_risk_score(predicted_area, temp, wind, rh)
        alert = get_alert_level(score)
        
        return jsonify({
            "risk_score": float(score),
            "alert_level": alert,
            "predicted_burned_area": float(predicted_area)
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Endpoint for seasonal profile
@app.route('/seasonal-profile', methods=['GET'])
def seasonal_profile():
    try:
        # Group by month and calculate average area and risk factors
        monthly_data = df.groupby('month_num').agg({
            'area': 'mean',
            'temp': 'mean',
            'RH': 'mean',
            'wind': 'mean',
            'rain': 'mean'
        }).reset_index()
        
        # Calculate risk score for each month
        monthly_data['risk_score'] = monthly_data.apply(
            lambda row: calculate_risk_score(row['area'], row['temp'], row['wind'], row['RH']),
            axis=1
        )
        
        # Convert month_num back to month names
        reverse_month_map = {v: k for k, v in month_map.items()}
        monthly_data['month'] = monthly_data['month_num'].map(reverse_month_map)
        
        # Sort by month_num for chronological order
        monthly_data = monthly_data.sort_values('month_num')
        
        return jsonify(monthly_data.to_dict(orient='records'))
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Endpoint for historical matching
@app.route('/historical-matching', methods=['POST'])
def historical_matching():
    data = request.json
    
    if not data:
        return jsonify({"error": "No input data provided"}), 400
    
    try:
        # Extract input parameters
        temp = data.get('temp', 20)
        rh = data.get('RH', 50)
        wind = data.get('wind', 4)
        rain = data.get('rain', 0)
        
        # Find similar historical conditions
        # Calculate Euclidean distance for each record
        df['distance'] = np.sqrt(
            (df['temp'] - temp) ** 2 +
            (df['RH'] - rh) ** 2 +
            (df['wind'] - wind) ** 2 +
            (df['rain'] - rain) ** 2
        )
        
        # Get top 5 most similar records
        similar_records = df.sort_values('distance').head(5)
        
        # Prepare response
        result = []
        for _, record in similar_records.iterrows():
            result.append({
                "date": f"{record['month']} {record['day']}",
                "temp": float(record['temp']),
                "RH": float(record['RH']),
                "wind": float(record['wind']),
                "rain": float(record['rain']),
                "burned_area": float(record['area']),
                "similarity_score": float(100 - min(100, record['distance'] * 10))
            })
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Endpoint for alerts
@app.route('/alerts', methods=['POST'])
def alerts():
    data = request.json
    
    if not data:
        return jsonify({"error": "No input data provided"}), 400
    
    try:
        # Preprocess input
        processed_input = preprocess_input(data)
        
        # Make prediction
        log_prediction = model.predict(processed_input)[0]
        predicted_area = np.exp(log_prediction) - 1
        
        # Calculate risk score
        temp = data.get('temp', 20)
        wind = data.get('wind', 4)
        rh = data.get('RH', 50)
        
        score = calculate_risk_score(predicted_area, temp, wind, rh)
        alert = get_alert_level(score)
        
        # Add recommendations based on alert level
        recommendations = []
        if alert["level"] == "low":
            recommendations = [
                "Maintain regular monitoring schedules",
                "Ensure equipment is in working order",
                "Review fire prevention protocols"
            ]
        elif alert["level"] == "moderate":
            recommendations = [
                "Increase patrol frequency in vulnerable areas",
                "Check water sources and access routes",
                "Alert local fire departments of elevated risk",
                "Restrict high-risk activities in forest areas"
            ]
        elif alert["level"] == "high":
            recommendations = [
                "Deploy additional personnel to high-risk areas",
                "Prepare firefighting equipment for immediate use",
                "Establish communication channels with emergency services",
                "Consider restricting public access to vulnerable areas",
                "Monitor weather conditions closely"
            ]
        else:  # extreme
            recommendations = [
                "Activate emergency response protocols",
                "Deploy all available resources to high-risk areas",
                "Evacuate vulnerable communities if necessary",
                "Establish command centers and coordination with all agencies",
                "Implement full restrictions on activities that could cause fires",
                "Continuous monitoring of all vulnerable areas"
            ]
        
        return jsonify({
            "risk_score": float(score),
            "alert_level": alert,
            "predicted_burned_area": float(predicted_area),
            "recommendations": recommendations
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Endpoint for fire spread simulation
@app.route('/fire-simulation', methods=['POST'])
def fire_simulation():
    data = request.json
    
    if not data:
        return jsonify({"error": "No input data provided"}), 400
    
    try:
        # Extract parameters
        wind_speed = data.get('wind', 4)
        wind_direction = data.get('wind_direction', 0)  # 0-360 degrees
        temp = data.get('temp', 20)
        rh = data.get('RH', 50)
        
        # Mock simulation - in a real system, this would use a proper fire spread model
        # Here we're creating a simplified simulation based on wind and temperature
        
        # Base spread rate influenced by temperature and RH
        base_spread_rate = 0.5 + (temp / 40) - (rh / 200)
        base_spread_rate = max(0.1, min(1.5, base_spread_rate))
        
        # Wind influence on spread rate and direction
        wind_factor = 1 + (wind_speed / 10)
        
        # Create a grid representing the spread over time (6 hours)
        hours = 6
        grid_size = 20
        spread_grid = []
        
        # Initial fire at center
        center = grid_size // 2
        current_grid = np.zeros((grid_size, grid_size))
        current_grid[center, center] = 100  # Fire intensity at origin
        
        # Direction vectors based on wind direction
        wind_rad = np.radians(wind_direction)
        dx = np.sin(wind_rad) * wind_factor
        dy = np.cos(wind_rad) * wind_factor
        
        # Simulate spread for each hour
        for hour in range(hours):
            # Save current state
            spread_grid.append(current_grid.copy().tolist())
            
            # Create new grid for next hour
            new_grid = current_grid.copy()
            
            # Spread fire based on current state
            for i in range(1, grid_size-1):
                for j in range(1, grid_size-1):
                    if current_grid[i, j] > 0:
                        # Spread to neighbors with intensity decay
                        spread_intensity = current_grid[i, j] * base_spread_rate
                        
                        # Directional spread based on wind
                        # More spread in wind direction
                        new_grid[min(grid_size-1, max(0, int(i + dy)))][ 
                              min(grid_size-1, max(0, int(j + dx)))] += spread_intensity * 0.4
                        
                        # Some spread in other directions
                        for ni, nj in [(i+1, j), (i-1, j), (i, j+1), (i, j-1)]:
                            if 0 <= ni < grid_size and 0 <= nj < grid_size:
                                new_grid[ni, nj] += spread_intensity * 0.15
            
            current_grid = new_grid
        
        # Calculate affected area and max intensity
        affected_cells = np.sum(current_grid > 10)
        max_intensity = np.max(current_grid)
        affected_area = affected_cells / (grid_size * grid_size) * 100  # as percentage
        
        return jsonify({
            "spread_grid": spread_grid,
            "hours_simulated": hours,
            "affected_area_percent": float(affected_area),
            "max_intensity": float(max_intensity),
            "base_spread_rate": float(base_spread_rate),
            "wind_influence": float(wind_factor)
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Endpoint for resource suggestions
@app.route('/resource-suggestions', methods=['POST'])
def resource_suggestions():
    data = request.json
    
    if not data:
        return jsonify({"error": "No input data provided"}), 400
    
    try:
        # Extract parameters
        risk_score = data.get('risk_score', 50)
        predicted_area = data.get('predicted_area', 10)
        locations = data.get('locations', [])
        
        # If no locations provided, create some mock locations
        if not locations:
            locations = [
                {"name": "North Ridge", "lat": 40.7128, "lon": -74.0060, "risk_factor": 0.8},
                {"name": "East Valley", "lat": 40.7328, "lon": -73.9860, "risk_factor": 0.6},
                {"name": "South Plains", "lat": 40.6928, "lon": -74.0160, "risk_factor": 0.9},
                {"name": "West Hills", "lat": 40.7228, "lon": -74.0260, "risk_factor": 0.7},
                {"name": "Central Forest", "lat": 40.7028, "lon": -74.0000, "risk_factor": 0.85}
            ]
        
        # Calculate resource allocation based on risk
        total_resources = 100  # Total available resources (personnel, equipment, etc.)
        
        # Adjust total resources based on overall risk and predicted area
        adjusted_resources = total_resources * (risk_score / 100) * (1 + min(1, predicted_area / 50))
        
        # Allocate resources to locations based on their risk factors
        total_risk_factor = sum(loc["risk_factor"] for loc in locations)
        
        resource_allocation = []
        for location in locations:
            # Calculate resources for this location
            location_resources = int(adjusted_resources * (location["risk_factor"] / total_risk_factor))
            
            # Determine resource types
            firefighters = int(location_resources * 0.6)  # 60% personnel
            vehicles = max(1, int(firefighters / 5))  # 1 vehicle per 5 firefighters
            aircraft = 1 if location["risk_factor"] > 0.8 and risk_score > 70 else 0
            
            resource_allocation.append({
                "location": location["name"],
                "coordinates": {"lat": location["lat"], "lon": location["lon"]},
                "risk_factor": location["risk_factor"],
                "resources": {
                    "firefighters": firefighters,
                    "vehicles": vehicles,
                    "aircraft": aircraft,
                    "total_allocated": location_resources
                },
                "priority": "High" if location["risk_factor"] > 0.7 else "Medium" if location["risk_factor"] > 0.5 else "Low"
            })
        
        # Sort by priority (risk factor)
        resource_allocation.sort(key=lambda x: x["risk_factor"], reverse=True)
        
        return jsonify({
            "total_available_resources": total_resources,
            "total_allocated_resources": int(adjusted_resources),
            "resource_allocation": resource_allocation
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# API endpoint for external integrations
@app.route('/api/get-risk', methods=['GET'])
def get_risk_api():
    try:
        # Get parameters from query string
        lat = request.args.get('lat', type=float)
        lon = request.args.get('lon', type=float)
        
        if lat is None or lon is None:
            return jsonify({"error": "Latitude and longitude are required"}), 400
        
        # In a real system, we would use the coordinates to get weather data
        # For this mock, we'll generate some reasonable values based on coordinates
        
        # Mock weather data generation based on coordinates
        # This is just for demonstration - in a real system, you'd fetch actual weather data
        seed = int(abs(lat * 100) + abs(lon * 100))
        random.seed(seed)
        
        temp = random.uniform(15, 35)  # Temperature between 15-35°C
        rh = random.uniform(30, 80)    # Relative humidity between 30-80%
        wind = random.uniform(1, 8)    # Wind speed between 1-8 km/h
        rain = random.uniform(0, 0.5)  # Rain between 0-0.5 mm
        
        # Get current month and day
        now = datetime.now()
        month = now.strftime('%b').lower()
        day = now.strftime('%a').lower()
        
        # Prepare input data
        input_data = {
            'temp': temp,
            'RH': rh,
            'wind': wind,
            'rain': rain,
            'month': month,
            'day': day
        }
        
        # Preprocess input
        processed_input = preprocess_input(input_data)
        
        # Make prediction
        log_prediction = model.predict(processed_input)[0]
        predicted_area = np.exp(log_prediction) - 1
        
        # Calculate risk score
        score = calculate_risk_score(predicted_area, temp, wind, rh)
        alert = get_alert_level(score)
        
        # Prepare response
        response = {
            "coordinates": {"lat": lat, "lon": lon},
            "weather": {
                "temperature": round(temp, 1),
                "relative_humidity": round(rh, 1),
                "wind_speed": round(wind, 1),
                "rainfall": round(rain, 3)
            },
            "fire_risk": {
                "score": round(score, 1),
                "level": alert["level"],
                "message": alert["message"],
                "predicted_burned_area": round(predicted_area, 2)
            },
            "timestamp": datetime.now().isoformat()
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)