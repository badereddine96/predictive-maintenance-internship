#!/bin/bash
# Quick start script for the Predictive Maintenance Web Application

echo "================================================================================"
echo "PREDICTIVE MAINTENANCE - WEB APPLICATION"
echo "================================================================================"
echo ""

# Check if virtual environment exists
if [ ! -d "../.venv" ]; then
    echo "⚠️  Virtual environment not found. Creating one..."
    python3 -m venv ../.venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source ../.venv/bin/activate

# Install dependencies
echo "Installing web dependencies..."
pip install -q -r requirements_web.txt

# Check if model exists
if [ ! -f "../models/best_model.joblib" ]; then
    echo ""
    echo "⚠️  WARNING: Model file not found at models/best_model.joblib"
    echo "Please train the model first:"
    echo "  python scripts/train_model.py"
    echo ""
    read -p "Press Enter to continue anyway or Ctrl+C to exit..."
fi

# Start the application
echo ""
echo "Starting Flask application..."
echo "================================================================================"
python app.py
