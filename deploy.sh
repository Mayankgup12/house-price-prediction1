#!/bin/bash

# House Price Predictor Deployment Script
# This script helps deploy the application to various platforms

set -e

echo "🏡 House Price Predictor - Deployment Script"
echo "============================================="

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Function to train model
train_model() {
    echo "📊 Training the machine learning model..."
    python train_model.py
    echo "✅ Model trained successfully!"
}

# Function to run tests
run_tests() {
    echo "🧪 Running tests..."
    if command_exists pytest; then
        pytest tests/ -v
        echo "✅ Tests passed!"
    else
        echo "⚠️  pytest not found, skipping tests"
    fi
}

# Function to deploy to Heroku
deploy_heroku() {
    echo "🚀 Deploying to Heroku..."
    
    if ! command_exists heroku; then
        echo "❌ Heroku CLI not found. Please install it first."
        echo "   Visit: https://devcenter.heroku.com/articles/heroku-cli"
        exit 1
    fi
    
    # Check if git repository exists
    if [ ! -d ".git" ]; then
        echo "📁 Initializing git repository..."
        git init
        git add .
        git commit -m "Initial commit"
    fi
    
    # Create Heroku app if it doesn't exist
    if ! heroku apps:info >/dev/null 2>&1; then
        echo "🔧 Creating Heroku app..."
        heroku create
    fi
    
    # Deploy
    echo "📤 Pushing to Heroku..."
    git add .
    git commit -m "Deploy to Heroku"
    git push heroku main
    
    # Train model on Heroku
    echo "🤖 Training model on Heroku..."
    heroku run python train_model.py
    
    echo "✅ Deployed to Heroku successfully!"
    echo "🌐 Your app is available at: $(heroku info -s | grep web_url | cut -d= -f2)"
}

# Function to deploy with Docker
deploy_docker() {
    echo "🐳 Deploying with Docker..."
    
    if ! command_exists docker; then
        echo "❌ Docker not found. Please install Docker first."
        exit 1
    fi
    
    # Build and run with docker-compose
    if command_exists docker-compose; then
        echo "🔧 Building and running with docker-compose..."
        docker-compose up --build -d
        echo "✅ Docker deployment successful!"
        echo "🌐 Your app is available at: http://localhost:5000"
    else
        echo "🔧 Building Docker image..."
        docker build -t house-price-predictor .
        
        echo "🚀 Running Docker container..."
        docker run -d -p 5000:5000 --name house-price-predictor house-price-predictor
        
        echo "✅ Docker deployment successful!"
        echo "🌐 Your app is available at: http://localhost:5000"
    fi
}

# Function to deploy to Railway
deploy_railway() {
    echo "🚂 Deploying to Railway..."
    
    if ! command_exists railway; then
        echo "❌ Railway CLI not found. Please install it first."
        echo "   Run: npm install -g @railway/cli"
        exit 1
    fi
    
    echo "🔧 Deploying to Railway..."
    railway up
    
    echo "✅ Deployed to Railway successfully!"
}

# Function to deploy to Vercel
deploy_vercel() {
    echo "⚡ Deploying to Vercel..."
    
    if ! command_exists vercel; then
        echo "❌ Vercel CLI not found. Please install it first."
        echo "   Run: npm install -g vercel"
        exit 1
    fi
    
    echo "🔧 Deploying to Vercel..."
    vercel --prod
    
    echo "✅ Deployed to Vercel successfully!"
}

# Function to run locally
run_local() {
    echo "🏠 Running locally..."
    
    # Install dependencies if needed
    if [ ! -d "venv" ]; then
        echo "📦 Creating virtual environment..."
        python -m venv venv
    fi
    
    echo "📦 Installing dependencies..."
    source venv/bin/activate
    pip install -r requirements.txt
    
    # Train model
    train_model
    
    # Run tests
    run_tests
    
    echo "🚀 Starting local server..."
    python app.py
}

# Main script
case "${1:-local}" in
    "local")
        run_local
        ;;
    "heroku")
        train_model
        run_tests
        deploy_heroku
        ;;
    "docker")
        train_model
        run_tests
        deploy_docker
        ;;
    "railway")
        train_model
        run_tests
        deploy_railway
        ;;
    "vercel")
        train_model
        run_tests
        deploy_vercel
        ;;
    "test")
        run_tests
        ;;
    "train")
        train_model
        ;;
    *)
        echo "Usage: $0 {local|heroku|docker|railway|vercel|test|train}"
        echo ""
        echo "Options:"
        echo "  local   - Run the application locally"
        echo "  heroku  - Deploy to Heroku"
        echo "  docker  - Deploy using Docker"
        echo "  railway - Deploy to Railway"
        echo "  vercel  - Deploy to Vercel"
        echo "  test    - Run tests only"
        echo "  train   - Train model only"
        exit 1
        ;;
esac 