import os
import logging
from flask import Flask, render_template, request, jsonify
from datetime import datetime
from config import config
from utils.data_processor import DataProcessor
from utils.models import PredictionModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
env = os.environ.get('FLASK_ENV', 'development')
app.config.from_object(config[env])

# Global variables for model and data
data_processor = None
prediction_model = None

def initialize_app():
    """Initialize the application with model and data"""
    global data_processor, prediction_model
    
    try:
        # Initialize data processor
        data_processor = DataProcessor(app.config['DATA_PATH'])
        data_processor.load_data()
        X = data_processor.preprocess()
        y = data_processor.df['IceCreamsSold'].values
        
        # Initialize and train model
        prediction_model = PredictionModel()
        metrics = prediction_model.train(X, y)
        
        logger.info(f"Model trained successfully. R² Score: {metrics['r2_score']:.4f}")
        logger.info(f"RMSE: {metrics['rmse']:.2f}, MAE: {metrics['mae']:.2f}")
        
    except Exception as e:
        logger.error(f"Failed to initialize app: {str(e)}", exc_info=True)
        raise

# Initialize app on startup
try:
    initialize_app()
except Exception as e:
    logger.error(f"Application initialization failed: {str(e)}")

# ==================== ROUTES ====================

@app.route('/')
def index():
    """Render the home page"""
    try:
        if data_processor is None or prediction_model is None:
            logger.error("Application not initialized")
            return render_template('base.html', 
                                 days=[], 
                                 months=[],
                                 stats=None,
                                 model_info=None,
                                 result=None), 500
        
        # Get available options
        features = data_processor.get_features_metadata()
        stats = data_processor.get_stats()
        model_metrics = prediction_model.get_metrics()
        coefficients = prediction_model.explain_model()
        
        model_info = {
            'r2_score': f"{model_metrics['r2_score']:.4f}",
            'mae': f"{model_metrics['mae']:.2f}",
            'rmse': f"{model_metrics['rmse']:.2f}",
            'samples': model_metrics['samples'],
            'temperature_coef': f"{coefficients['coefficients'].get('Temperature', 0):.4f}",
            'rainfall_coef': f"{coefficients['coefficients'].get('Rainfall', 0):.4f}",
            'day_coef': f"{coefficients['coefficients'].get('Day of Week', 0):.4f}",
            'month_coef': f"{coefficients['coefficients'].get('Month', 0):.4f}",
        }
        
        return render_template('base.html',
                             days=features['days'],
                             months=features['months'],
                             stats=stats,
                             model_info=model_info,
                             result=None)
    except Exception as e:
        logger.error(f"Error rendering index page: {str(e)}", exc_info=True)
        return render_template('base.html', 
                             days=[],
                             months=[],
                             stats=None,
                             model_info=None,
                             result=None), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction form submission"""
    try:
        if data_processor is None or prediction_model is None:
            result = {'error': 'Application not initialized'}
            return render_template('base.html',
                                 days=data_processor.get_features_metadata()['days'] if data_processor else [],
                                 months=data_processor.get_features_metadata()['months'] if data_processor else [],
                                 stats=data_processor.get_stats() if data_processor else None,
                                 model_info=None,
                                 result=result), 503
        
        # Get form data
        temperature = float(request.form.get('temperature', 0))
        rainfall = float(request.form.get('rainfall', 0))
        day_of_week = request.form.get('day_of_week', '').strip()
        month = request.form.get('month', '').strip()
        
        # Validate inputs
        if not day_of_week or not month:
            result = {'error': 'Please select both day of week and month'}
            features = data_processor.get_features_metadata()
            return render_template('base.html',
                                 days=features['days'],
                                 months=features['months'],
                                 stats=data_processor.get_stats(),
                                 model_info=None,
                                 result=result)
        
        if not (0 <= temperature <= 150):
            result = {'error': 'Temperature must be between 0 and 150°F'}
            features = data_processor.get_features_metadata()
            return render_template('base.html',
                                 days=features['days'],
                                 months=features['months'],
                                 stats=data_processor.get_stats(),
                                 model_info=None,
                                 result=result)
        
        if not (0 <= rainfall <= 10):
            result = {'error': 'Rainfall must be between 0 and 10 inches'}
            features = data_processor.get_features_metadata()
            return render_template('base.html',
                                 days=features['days'],
                                 months=features['months'],
                                 stats=data_processor.get_stats(),
                                 model_info=None,
                                 result=result)
        
        # Make prediction
        encoded_input = data_processor.encode_input(temperature, rainfall, day_of_week, month)
        prediction = float(prediction_model.predict([encoded_input])[0])
        prediction = max(0, prediction)
        
        metrics = prediction_model.get_metrics()
        confidence = 'high' if metrics['r2_score'] > 0.8 else 'medium'
        
        result = {
            'prediction': f"{prediction:.2f}",
            'input': {
                'temperature': temperature,
                'rainfall': rainfall,
                'day_of_week': day_of_week,
                'month': month,
            },
            'confidence': confidence,
            'model_r2': f"{metrics['r2_score']:.4f}",
        }
        
        logger.info(f"Prediction made: {result}")
        
        features = data_processor.get_features_metadata()
        coefficients = prediction_model.explain_model()
        model_info = {
            'r2_score': f"{metrics['r2_score']:.4f}",
            'mae': f"{metrics['mae']:.2f}",
            'rmse': f"{metrics['rmse']:.2f}",
            'samples': metrics['samples'],
            'temperature_coef': f"{coefficients['coefficients'].get('Temperature', 0):.4f}",
            'rainfall_coef': f"{coefficients['coefficients'].get('Rainfall', 0):.4f}",
            'day_coef': f"{coefficients['coefficients'].get('Day of Week', 0):.4f}",
            'month_coef': f"{coefficients['coefficients'].get('Month', 0):.4f}",
        }
        
        return render_template('base.html',
                             days=features['days'],
                             months=features['months'],
                             stats=data_processor.get_stats(),
                             model_info=model_info,
                             result=result)
        
    except ValueError as e:
        logger.warning(f"Validation error in prediction: {str(e)}")
        result = {'error': f'Invalid input: {str(e)}'}
        features = data_processor.get_features_metadata()
        return render_template('base.html',
                             days=features['days'],
                             months=features['months'],
                             stats=data_processor.get_stats(),
                             model_info=None,
                             result=result)
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}", exc_info=True)
        result = {'error': 'Prediction failed. Please try again.'}
        features = data_processor.get_features_metadata() if data_processor else {'days': [], 'months': []}
        return render_template('base.html',
                             days=features['days'],
                             months=features['months'],
                             stats=data_processor.get_stats() if data_processor else None,
                             model_info=None,
                             result=result), 500

@app.route('/api/metadata', methods=['GET'])
def get_metadata():
    """Get data and model metadata"""
    try:
        if data_processor is None or prediction_model is None:
            return jsonify({'error': 'Application not initialized'}), 503
        
        metadata = {
            'features': data_processor.get_features_metadata(),
            'stats': data_processor.get_stats(),
            'model': {
                'metrics': prediction_model.get_metrics(),
                'explanation': prediction_model.explain_model(),
                'timestamp': datetime.now().isoformat(),
            }
        }
        return jsonify(metadata), 200
    
    except Exception as e:
        logger.error(f"Error getting metadata: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to retrieve metadata'}), 500

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Make a prediction based on input parameters"""
    try:
        if data_processor is None or prediction_model is None:
            return jsonify({'error': 'Application not initialized'}), 503
        
        # Get JSON data
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['temperature', 'rainfall', 'day_of_week', 'month']
        if not all(field in data for field in required_fields):
            return jsonify({
                'error': 'Missing required fields',
                'required': required_fields
            }), 400
        
        # Extract and validate inputs
        temperature = float(data.get('temperature'))
        rainfall = float(data.get('rainfall'))
        day_of_week = str(data.get('day_of_week')).strip()
        month = str(data.get('month')).strip()
        
        # Validate ranges
        if not (0 <= temperature <= 150):
            return jsonify({'error': 'Temperature must be between 0 and 150 F'}), 400
        if not (0 <= rainfall <= 10):
            return jsonify({'error': 'Rainfall must be between 0 and 10 inches'}), 400
        
        # Encode and predict
        encoded_input = data_processor.encode_input(temperature, rainfall, day_of_week, month)
        prediction = float(prediction_model.predict([encoded_input])[0])
        
        # Ensure non-negative prediction
        prediction = max(0, prediction)
        
        response = {
            'prediction': round(prediction, 2),
            'input': {
                'temperature': temperature,
                'rainfall': rainfall,
                'day_of_week': day_of_week,
                'month': month,
            },
            'confidence': 'high' if prediction_model.get_metrics()['r2_score'] > 0.8 else 'medium',
            'model_r2': round(prediction_model.get_metrics()['r2_score'], 4),
            'timestamp': datetime.now().isoformat(),
        }
        
        logger.info(f"Prediction made: {response}")
        return jsonify(response), 200
    
    except ValueError as e:
        logger.warning(f"Validation error in prediction: {str(e)}")
        return jsonify({'error': f'Invalid input: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}", exc_info=True)
        return jsonify({'error': 'Prediction failed. Please try again.'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        health_status = {
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'initialized': data_processor is not None and prediction_model is not None,
        }
        return jsonify(health_status), 200
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}", exc_info=True)
        return jsonify({'status': 'unhealthy', 'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Resource not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}", exc_info=True)
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Production: use gunicorn or waitress
    # Development: use Flask dev server
    if env == 'production':
        logger.info("Running in production mode")
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        logger.info("Running in development mode")
        app.run(host='127.0.0.1', port=5000, debug=True)
