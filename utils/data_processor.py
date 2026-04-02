import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os


class DataProcessor:
    """Handle data loading, encoding, and preprocessing"""

    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None
        self.day_encoder = LabelEncoder()
        self.month_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.day_mapping = None
        self.month_mapping = None

    def load_data(self):
        """Load data from CSV file"""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"Data file not found: {self.csv_path}")
        self.df = pd.read_csv(self.csv_path)
        return self.df

    def preprocess(self):
        """Preprocess data with encoding and scaling"""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        # Encode categorical variables
        self.df['DayOfWeek_encoded'] = self.day_encoder.fit_transform(self.df['DayOfWeek'])
        self.df['Month_encoded'] = self.month_encoder.fit_transform(self.df['Month'])

        # Create mappings for API responses
        self.day_mapping = dict(
            zip(self.day_encoder.transform(self.day_encoder.classes_), self.day_encoder.classes_)
        )
        self.month_mapping = dict(
            zip(self.month_encoder.transform(self.month_encoder.classes_), self.month_encoder.classes_)
        )

        # Select features
        X = self.df[['Temperature', 'Rainfall', 'DayOfWeek_encoded', 'Month_encoded']].values
        self.scaler.fit(X)

        return X

    def get_features_metadata(self):
        """Get metadata about features for frontend"""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        return {
            'days': sorted(self.df['DayOfWeek'].unique().tolist()),
            'months': sorted(self.df['Month'].unique().tolist()),
            'temperature': {
                'min': float(self.df['Temperature'].min()),
                'max': float(self.df['Temperature'].max()),
                'mean': float(self.df['Temperature'].mean()),
            },
            'rainfall': {
                'min': float(self.df['Rainfall'].min()),
                'max': float(self.df['Rainfall'].max()),
                'mean': float(self.df['Rainfall'].mean()),
            },
            'sales': {
                'min': int(self.df['IceCreamsSold'].min()),
                'max': int(self.df['IceCreamsSold'].max()),
                'mean': int(self.df['IceCreamsSold'].mean()),
            },
        }

    def encode_input(self, temperature, rainfall, day_of_week, month):
        """Encode input values for prediction"""
        try:
            day_encoded = self.day_encoder.transform([day_of_week])[0]
            month_encoded = self.month_encoder.transform([month])[0]
            return [temperature, rainfall, day_encoded, month_encoded]
        except ValueError as e:
            raise ValueError(f"Invalid input values: {str(e)}")

    def get_stats(self):
        """Get data statistics"""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        return {
            'total_records': int(len(self.df)),
            'average_sales': float(self.df['IceCreamsSold'].mean()),
            'max_sales': int(self.df['IceCreamsSold'].max()),
            'min_sales': int(self.df['IceCreamsSold'].min()),
        }
