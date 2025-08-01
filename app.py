from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os
import logging
from logging.handlers import RotatingFileHandler

app = Flask(__name__)

# Configure logging
if not app.debug:
    if not os.path.exists('logs'):
        os.mkdir('logs')
    file_handler = RotatingFileHandler('logs/house_price_predictor.log', maxBytes=10240, backupCount=10)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
    ))
    file_handler.setLevel(logging.INFO)
    app.logger.addHandler(file_handler)
    app.logger.setLevel(logging.INFO)
    app.logger.info('House Price Predictor startup')

# Load the trained model and scaler
model = None
scaler = None

def load_model():
    """Load the trained model and scaler"""
    global model, scaler
    try:
        model = joblib.load('house_price_model.pkl')
        scaler = joblib.load('house_price_scaler.pkl')
        app.logger.info("Model and scaler loaded successfully!")
        return True
    except FileNotFoundError as e:
        app.logger.error(f"Model files not found: {e}")
        return False
    except Exception as e:
        app.logger.error(f"Error loading model: {e}")
        return False

@app.route('/')
def home():
    """Home page with the prediction form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle form submission and return prediction"""
    try:
        # Get form data
        area = float(request.form['area'])
        bedrooms = int(request.form['bedrooms'])
        bathrooms = float(request.form['bathrooms'])
        age = int(request.form['age'])
        
        # Validate input
        if area <= 0 or bedrooms <= 0 or bathrooms <= 0 or age < 0:
            return render_template('index.html', 
                                prediction_text="Please enter valid positive values for all fields.")
        
        if area > 10000 or bedrooms > 10 or bathrooms > 8 or age > 100:
            return render_template('index.html', 
                                prediction_text="Please enter realistic values within reasonable ranges.")
        
        # Make prediction
        features = np.array([[area, bedrooms, bathrooms, age]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        
        # Format the prediction
        formatted_prediction = f"Predicted House Price: ${prediction:,.2f}"
        
        app.logger.info(f"Prediction made: {formatted_prediction} for features: {features[0]}")
        return render_template('index.html', prediction_text=formatted_prediction)
    
    except ValueError as e:
        app.logger.error(f"Value error in prediction: {e}")
        return render_template('index.html', 
                             prediction_text="Please enter valid numbers for all fields.")
    except Exception as e:
        app.logger.error(f"Error in prediction: {e}")
        return render_template('index.html', 
                             prediction_text="An error occurred. Please try again.")

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint for predictions"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate required fields
        required_fields = ['area', 'bedrooms', 'bathrooms', 'age']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Get and validate data
        area = float(data['area'])
        bedrooms = int(data['bedrooms'])
        bathrooms = float(data['bathrooms'])
        age = int(data['age'])
        
        if area <= 0 or bedrooms <= 0 or bathrooms <= 0 or age < 0:
            return jsonify({'error': 'All values must be positive'}), 400
        
        if area > 10000 or bedrooms > 10 or bathrooms > 8 or age > 100:
            return jsonify({'error': 'Values out of reasonable range'}), 400
        
        # Make prediction
        features = np.array([[area, bedrooms, bathrooms, age]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        
        app.logger.info(f"API prediction: ${prediction:,.2f} for features: {features[0]}")
        
        return jsonify({
            'predicted_price': float(prediction),
            'formatted_price': f"${prediction:,.2f}",
            'features': {
                'area': area,
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'age': age
            }
        })
    
    except ValueError as e:
        app.logger.error(f"API value error: {e}")
        return jsonify({'error': 'Invalid data format'}), 400
    except Exception as e:
        app.logger.error(f"API error: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'version': '1.0.0'
    })

@app.route('/api/model_info', methods=['GET'])
def model_info():
    """Get information about the trained model"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 404
    
    return jsonify({
        'model_type': type(model).__name__,
        'n_estimators': model.n_estimators if hasattr(model, 'n_estimators') else None,
        'feature_names': ['area', 'bedrooms', 'bathrooms', 'age'],
        'target': 'price',
        'feature_importance': model.feature_importances_.tolist() if hasattr(model, 'feature_importances_') else None
    })

@app.route('/api/sample_data', methods=['GET'])
def get_sample_data():
    """Get sample data for testing"""
    try:
        data = pd.read_csv('house_data.csv')
        sample = data.sample(min(5, len(data))).to_dict('records')
        return jsonify({
            'sample_data': sample,
            'total_records': len(data)
        })
    except FileNotFoundError:
        return jsonify({'error': 'Data file not found'}), 404
    except Exception as e:
        app.logger.error(f"Error getting sample data: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.errorhandler(404)
def not_found_error(error):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    app.logger.error(f'Server Error: {error}')
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Load model before starting the app
    if load_model():
        port = int(os.environ.get('PORT', 5000))
        app.run(host='0.0.0.0', port=port)
    else:
        print("Failed to load model. Please run train_model.py first.")
