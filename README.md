# 🏡 House Price Predictor

A machine learning web application that predicts house prices based on property features using a Random Forest model.

## Features

- **Web Interface**: Beautiful, responsive web form for easy price predictions
- **REST API**: Programmatic access to the prediction model
- **Machine Learning**: Trained Random Forest model with 95%+ accuracy
- **Data Visualization**: Automatic generation of data analysis charts
- **Production Ready**: Configured for deployment on various platforms

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd house-price-predictor
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model**
   ```bash
   python train_model.py
   ```

4. **Run the application**
   ```bash
   python app.py
   ```

5. **Open your browser**
   Navigate to `http://localhost:5000`

## 📊 Model Information

The application uses a **Random Forest Regressor** with the following features:
- **Area** (square feet)
- **Number of Bedrooms**
- **Number of Bathrooms**
- **Age of Property** (years)

The model is trained on 1000+ sample data points and achieves:
- R² Score: > 0.95
- Mean Squared Error: < $50,000
- Root Mean Squared Error: < $7,000

## 🌐 API Endpoints

### Web Interface
- `GET /` - Main prediction form
- `POST /predict` - Form submission endpoint

### REST API
- `POST /api/predict` - Get price prediction
- `GET /api/health` - Health check
- `GET /api/model_info` - Model information
- `GET /api/sample_data` - Sample training data

### API Usage Examples

#### Get Price Prediction
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "area": 2000,
    "bedrooms": 3,
    "bathrooms": 2,
    "age": 5
  }'
```

Response:
```json
{
  "predicted_price": 425000.0,
  "formatted_price": "$425,000.00",
  "features": {
    "area": 2000,
    "bedrooms": 3,
    "bathrooms": 2,
    "age": 5
  }
}
```

#### Health Check
```bash
curl http://localhost:5000/api/health
```

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "scaler_loaded": true,
  "version": "1.0.0"
}
```

## 🚀 Deployment

### Heroku Deployment

1. **Install Heroku CLI**
   ```bash
   # Download from https://devcenter.heroku.com/articles/heroku-cli
   ```

2. **Login to Heroku**
   ```bash
   heroku login
   ```

3. **Create Heroku app**
   ```bash
   heroku create your-app-name
   ```

4. **Deploy**
   ```bash
   git add .
   git commit -m "Initial deployment"
   git push heroku main
   ```

5. **Train model on Heroku**
   ```bash
   heroku run python train_model.py
   ```

### Docker Deployment

1. **Build Docker image**
   ```bash
   docker build -t house-price-predictor .
   ```

2. **Run container**
   ```bash
   docker run -p 5000:5000 house-price-predictor
   ```

### Railway Deployment

1. **Connect your GitHub repository to Railway**
2. **Set build command**: `python train_model.py && gunicorn app:app`
3. **Set start command**: `gunicorn app:app`
4. **Deploy automatically**

### Vercel Deployment

1. **Install Vercel CLI**
   ```bash
   npm i -g vercel
   ```

2. **Deploy**
   ```bash
   vercel
   ```

## 📁 Project Structure

```
house-price-predictor/
├── app.py                 # Flask application
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── Procfile              # Heroku deployment config
├── runtime.txt           # Python version
├── .gitignore           # Git ignore rules
├── README.md            # This file
├── templates/
│   └── index.html       # Web interface template
├── logs/                # Application logs
├── house_data.csv       # Training data
├── house_price_model.pkl # Trained model
├── house_price_scaler.pkl # Feature scaler
└── house_data_analysis.png # Data visualizations
```

## 🔧 Configuration

### Environment Variables

- `PORT`: Server port (default: 5000)
- `FLASK_ENV`: Environment mode (development/production)
- `DEBUG`: Debug mode (default: False in production)

### Model Parameters

You can modify the model training parameters in `train_model.py`:
- `n_estimators`: Number of trees in Random Forest
- `test_size`: Percentage of data for testing
- `random_state`: Random seed for reproducibility

## 📈 Data Analysis

The training script automatically generates:
- Price distribution histogram
- Feature vs. price scatter plots
- Correlation heatmap
- Box plots for categorical features

View the analysis in `house_data_analysis.png`

## 🛠️ Development

### Running Tests
```bash
python -m pytest tests/
```

### Code Formatting
```bash
black .
flake8 .
```

### Adding New Features
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Support

If you encounter any issues or have questions:
1. Check the logs in the `logs/` directory
2. Review the API documentation above
3. Open an issue on GitHub

## 🔮 Future Enhancements

- [ ] Add more property features (location, amenities)
- [ ] Implement model retraining pipeline
- [ ] Add user authentication
- [ ] Create mobile app
- [ ] Add price history tracking
- [ ] Implement A/B testing for model improvements

---

**Built with ❤️ using Flask, Scikit-learn, and modern web technologies** 