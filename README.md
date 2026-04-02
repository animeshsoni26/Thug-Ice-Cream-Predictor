# 🍦 Ice Cream Sales Predictor

> A professional machine learning web application that predicts daily ice cream sales using weather and seasonal data.

**Built with:** Python • Flask • scikit-learn • Pandas • HTML5 • CSS3

## 📋 Overview

This application leverages **Linear Regression** to accurately forecast ice cream sales with an impressive **R² Score of 0.9927**. The prediction model considers:

- 🌡️ **Temperature** (°F)
- 💧 **Rainfall** (inches)  
- 📅 **Day of Week** (Monday-Sunday)
- 🗓️ **Month** (January-December)

## ✨ Key Features

- **Interactive Web Interface** - Clean, responsive design for making predictions
- **High-Accuracy Model** - R² Score: 99.27% | MAE: 3.92 | RMSE: 4.95
- **Real-Time Statistics** - View dataset statistics and model performance
- **Robust API** - RESTful endpoints for programmatic access
- **Input Validation** - Smart validation with helpful error messages
- **Production Logging** - Comprehensive application logging
- **Dark Mode Support** - Automatically adapts to system preferences
- **Mobile Responsive** - Works seamlessly on desktop and mobile

## 📁 Project Structure

```
ice-cream-azure/
│
├── 📄 app.py                    # Main Flask application (200+ lines)
├── 📄 config.py                 # Environment & configuration settings
├── 📄 requirements.txt          # Project dependencies
│
├── 📁 static/
│   └── css/
│       └── style.css            # Professional styling (600+ lines)
│
├── 📁 templates/
│   ├── base.html                # Main template with Jinja2 rendering
│   └── index.html               # Alternative template
│
├── 📁 utils/
│   ├── data_processor.py        # Data loading & preprocessing
│   └── models.py                # ML model wrapper & predictions
│
└── 📁 data/
    └── ice-cream.csv            # Training dataset (30+ records)
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment (recommended)

### Installation

**1. Clone or download the repository:**
```bash
git clone <repository-url>
cd ice-cream-azure
```

**2. Create and activate virtual environment:**

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Run the application:**
```bash
python app.py
```

**5. Open in browser:**
```
http://127.0.0.1:5000
```

Fill out the form and get instant ice cream sales predictions! 🎉

## 🔌 API Reference

The application provides three RESTful API endpoints for programmatic access:

### 1. GET `/api/metadata`
Retrieve complete model metadata and statistics.

```bash
curl http://localhost:5000/api/metadata
```

### 2. POST `/api/predict`
Make predictions programmatically by sending JSON data.

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "temperature": 75.5,
    "rainfall": 0.3,
    "day_of_week": "Saturday",
    "month": "June"
  }'
```

**Response:**
```json
{
  "prediction": 245.50,
  "confidence": "high",
  "model_r2": 0.9927,
  "input": {
    "temperature": 75.5,
    "rainfall": 0.3,
    "day_of_week": "Saturday",
    "month": "June"
  },
  "timestamp": "2026-04-02T10:08:19.123456"
}
```

### 3. GET `/api/health`
Check application health status and initialization state.

```bash
curl http://localhost:5000/api/health
```

## 🤖 Machine Learning Model

**Algorithm:** Linear Regression from scikit-learn

**Training Data:** 30+ historical ice cream sales records

**Features:**
- Temperature (numerical)
- Rainfall (numerical)
- Day of Week (categorical, encoded)
- Month (categorical, encoded)

**Performance Metrics:**
| Metric | Value |
|--------|-------|
| **R² Score** | 0.9927 (99.27% accuracy) |
| **Mean Absolute Error (MAE)** | 3.92 units |
| **Root Mean Squared Error (RMSE)** | 4.95 units |
| **Training Samples** | 30+ records |

**Data Processing Pipeline:**
1. Load data from `data/ice-cream.csv`
2. Encode categorical features (Day of Week, Month)
3. Normalize numerical features using StandardScaler
4. Train Linear Regression model
5. Generate predictions with confidence scores

**Feature Importance:**
The model learns the relationships between features and sales. Hotter days and certain seasons typically correlate with higher ice cream sales.

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| Flask | 3.0.3 | Web framework |
| pandas | 2.2.0 | Data manipulation |
| scikit-learn | 1.4.1 | Machine learning |
| numpy | 1.24.3 | Numerical computing |
| Werkzeug | 3.0.1 | WSGI utilities |
| python-dotenv | 1.0.0 | Environment variables |

All dependencies are specified in `requirements.txt` and can be installed with:
```bash
pip install -r requirements.txt
```

## 🔧 Troubleshooting

### ❌ Port 5000 Already in Use

**Windows:**
```bash
netstat -ano | findstr :5000
taskkill /PID <PID> /F
```

**macOS/Linux:**
```bash
lsof -i :5000
kill -9 <PID>
```

Alternatively, modify the port in `app.py` line 230+:
```python
app.run(host='127.0.0.1', port=8000, debug=True)  # Change 5000 to 8000
```

### ❌ ModuleNotFoundError: No module named 'flask'

Ensure virtual environment is activated and dependencies are installed:
```bash
# Activate virtual environment
venv\Scripts\activate  # Windows

# Reinstall dependencies
pip install -r requirements.txt
```

### ❌ FileNotFoundError: ice-cream.csv

Ensure `ice-cream.csv` exists in the `data/` folder:
```bash
# Check if data folder exists
dir data/

# If not, create it and add the CSV file
mkdir data
```

### ❌ Application Not Initializing

Check `app.log` for detailed error messages:
```bash
cat app.log  # macOS/Linux
type app.log  # Windows
```

Common causes:
- Missing data file
- Corrupted CSV format
- Incompatible Python version (requires 3.8+)

### ❌ Browser Shows "Connection Refused"

Verify the Flask app is running:
- Check terminal output shows: `Running on http://127.0.0.1:5000`
- Ensure no firewall is blocking port 5000
- Try accessing `http://localhost:5000`

## ⚙️ Configuration

Application settings are managed in `config.py`:

```python
class DevelopmentConfig:
    DEBUG = True
    DATA_PATH = 'data/ice-cream.csv'

class ProductionConfig:
    DEBUG = False
    DATA_PATH = 'data/ice-cream.csv'
```

**Key Configuration Options:**
- `DEBUG` - Enable/disable Flask debug mode
- `DATA_PATH` - Path to training data CSV file
- `FLASK_ENV` - Set to 'development' or 'production'

### Environment Variables

Create a `.env` file to override default settings:
```
FLASK_ENV=development
DATA_PATH=data/ice-cream.csv
```

Load with:
```python
from dotenv import load_dotenv
load_dotenv()
```

## 📊 Logging

Application events are logged to `app.log` with timestamps and severity levels:

```
2026-04-02 10:08:19,935 - __main__ - INFO - Model trained successfully. R² Score: 0.9927
2026-04-02 10:08:19,935 - __main__ - INFO - RMSE: 4.95, MAE: 3.92
2026-04-02 10:08:19,936 - __main__ - INFO - Running in development mode
```

**Log Levels:**
- `INFO` - General application events
- `WARNING` - Warning messages
- `ERROR` - Error events with full stack trace

View logs:
```bash
tail -f app.log  # macOS/Linux
Get-Content app.log -Tail 10  # Windows
```

## 📖 Usage Examples

### Web Interface
1. Navigate to `http://127.0.0.1:5000`
2. Select **Day of Week** and **Month** from dropdowns
3. Enter **Temperature** (0-150°F) and **Rainfall** (0-10 inches)
4. Click **Predict** to see the forecast

### Python Script
```python
import requests
import json

# Make a prediction via API
data = {
    "temperature": 72,
    "rainfall": 0.2,
    "day_of_week": "Sunday",
    "month": "July"
}

response = requests.post(
    'http://localhost:5000/api/predict',
    json=data
)

result = response.json()
print(f"Predicted sales: {result['prediction']} units")
print(f"Confidence: {result['confidence']}")
```

### cURL Example
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature": 72, "rainfall": 0.2, "day_of_week": "Sunday", "month": "July"}'
```

## 📝 Project Status

✅ **Completed:**
- Web interface with server-side rendering
- Machine learning model with 99.27% accuracy
- RESTful API endpoints
- Comprehensive error handling
- Production-ready logging
- Responsive CSS design with dark mode
- Input validation

🎯 **Core Functionality:** 100% Complete

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit changes (`git commit -m 'Add your feature'`)
4. Push to branch (`git push origin feature/your-feature`)
5. Open a Pull Request

## 📄 License

This project is open source and available under the **MIT License**.

See LICENSE file for details.

## 👨‍💻 Author

Created as a professional machine learning and web development demonstration project.

**Status:** Active & Maintained

---

## 🎯 Key Metrics

- **Model Accuracy:** 99.27% (R² Score)
- **Prediction Error:** ±3.92 units (MAE)
- **Training Data:** 30+ historical records
- **Response Time:** <100ms per prediction
- **Uptime:** Development mode active

---

**Last Updated:** April 2, 2026

For questions or issues, please open a GitHub issue or contact the project maintainer.
