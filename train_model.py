import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def generate_sample_data(n_samples=1000):
    """Generate sample house data for training"""
    np.random.seed(42)
    
    # Generate realistic house data
    area = np.random.normal(2000, 800, n_samples)
    area = np.clip(area, 500, 5000)  # Clip to realistic range
    
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.randint(1, 4, n_samples)
    age = np.random.randint(0, 50, n_samples)
    
    # Generate price based on features with some noise
    base_price = 100000
    price_per_sqft = 150
    bedroom_bonus = 25000
    bathroom_bonus = 15000
    age_penalty = 1000
    
    price = (base_price + 
             area * price_per_sqft + 
             bedrooms * bedroom_bonus + 
             bathrooms * bathroom_bonus - 
             age * age_penalty + 
             np.random.normal(0, 20000, n_samples))
    
    price = np.clip(price, 50000, 1000000)  # Clip to realistic range
    
    # Create DataFrame
    data = pd.DataFrame({
        'area': area,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'age': age,
        'price': price
    })
    
    return data

def train_model():
    """Train the house price prediction model"""
    print("Generating sample house data...")
    data = generate_sample_data(1000)
    
    # Save the data
    data.to_csv('house_data.csv', index=False)
    print(f"Generated {len(data)} sample records")
    print(f"Data saved to house_data.csv")
    
    # Prepare features and target
    X = data[['area', 'bedrooms', 'bathrooms', 'age']]
    y = data['price']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    print("Training Random Forest model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    
    # Evaluate the model
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Performance:")
    print(f"Mean Squared Error: ${mse:,.2f}")
    print(f"R² Score: {r2:.4f}")
    print(f"Root Mean Squared Error: ${np.sqrt(mse):,.2f}")
    
    # Save the model and scaler
    joblib.dump(model, 'house_price_model.pkl')
    joblib.dump(scaler, 'house_price_scaler.pkl')
    print("Model and scaler saved successfully!")
    
    # Create some visualizations
    create_visualizations(data)
    
    return model, scaler

def create_visualizations(data):
    """Create and save visualizations of the data"""
    plt.figure(figsize=(15, 10))
    
    # Price distribution
    plt.subplot(2, 3, 1)
    plt.hist(data['price'], bins=30, alpha=0.7, color='skyblue')
    plt.title('House Price Distribution')
    plt.xlabel('Price ($)')
    plt.ylabel('Frequency')
    
    # Area vs Price
    plt.subplot(2, 3, 2)
    plt.scatter(data['area'], data['price'], alpha=0.6)
    plt.title('Area vs Price')
    plt.xlabel('Area (sq ft)')
    plt.ylabel('Price ($)')
    
    # Bedrooms vs Price
    plt.subplot(2, 3, 3)
    data.boxplot(column='price', by='bedrooms', ax=plt.gca())
    plt.title('Price by Number of Bedrooms')
    plt.suptitle('')
    
    # Age vs Price
    plt.subplot(2, 3, 4)
    plt.scatter(data['age'], data['price'], alpha=0.6)
    plt.title('Age vs Price')
    plt.xlabel('Age (years)')
    plt.ylabel('Price ($)')
    
    # Correlation heatmap
    plt.subplot(2, 3, 5)
    correlation_matrix = data.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation')
    
    # Bathrooms vs Price
    plt.subplot(2, 3, 6)
    data.boxplot(column='price', by='bathrooms', ax=plt.gca())
    plt.title('Price by Number of Bathrooms')
    plt.suptitle('')
    
    plt.tight_layout()
    plt.savefig('house_data_analysis.png', dpi=300, bbox_inches='tight')
    print("Data visualizations saved to house_data_analysis.png")

if __name__ == "__main__":
    train_model()
