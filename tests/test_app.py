import pytest
import json
from app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_home_page(client):
    """Test that the home page loads correctly"""
    response = client.get('/')
    assert response.status_code == 200
    assert b'House Price Predictor' in response.data

def test_health_check(client):
    """Test the health check endpoint"""
    response = client.get('/api/health')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert 'status' in data
    assert 'model_loaded' in data
    assert 'scaler_loaded' in data

def test_model_info_without_model(client):
    """Test model info endpoint when model is not loaded"""
    response = client.get('/api/model_info')
    assert response.status_code == 404

def test_predict_api_invalid_data(client):
    """Test API prediction with invalid data"""
    response = client.post('/api/predict', 
                          json={'area': -100, 'bedrooms': 3, 'bathrooms': 2, 'age': 5})
    assert response.status_code == 400

def test_predict_api_missing_fields(client):
    """Test API prediction with missing fields"""
    response = client.post('/api/predict', 
                          json={'area': 2000, 'bedrooms': 3})
    assert response.status_code == 400

def test_predict_api_no_data(client):
    """Test API prediction with no data"""
    response = client.post('/api/predict')
    assert response.status_code == 400

def test_404_error(client):
    """Test 404 error handling"""
    response = client.get('/nonexistent')
    assert response.status_code == 404 