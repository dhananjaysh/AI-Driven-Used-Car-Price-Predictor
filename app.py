from flask import Flask, render_template, request, jsonify, redirect, url_for
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-in-production'

class CarValuator:
    def __init__(self):
        self.model = None
        self.model_features = None
        self.is_trained = False
        self.model_stats = {}
        
    def create_sample_dataset(self, n_samples=5000):
        """Create a realistic sample dataset for used car valuations."""
        np.random.seed(42)
        
        # Define possible values
        makes = ['BMW', 'Mercedes-Benz', 'Audi', 'Volkswagen', 'Skoda', 'SEAT', 'Porsche', 'MINI']
        models = {
            'BMW': ['3 Series', '5 Series', 'X3', 'X5', '1 Series'],
            'Mercedes-Benz': ['C-Class', 'E-Class', 'GLC', 'A-Class', 'S-Class'],
            'Audi': ['A4', 'A6', 'Q5', 'A3', 'Q3'],
            'Volkswagen': ['Golf', 'Passat', 'Tiguan', 'Polo', 'T-Roc'],
            'Skoda': ['Octavia', 'Superb', 'Karoq', 'Fabia', 'Kodiaq'],
            'SEAT': ['Leon', 'Ibiza', 'Ateca', 'Arona', 'Tarraco'],
            'Porsche': ['911', 'Cayenne', 'Macan', 'Panamera', 'Taycan'],
            'MINI': ['Cooper', 'Countryman', 'Clubman', 'Convertible', 'Electric']
        }
        fuel_types = ['Petrol', 'Diesel', 'Electric', 'Hybrid']
        
        data = []
        current_year = 2024
        
        for _ in range(n_samples):
            make = np.random.choice(makes)
            model = np.random.choice(models[make])
            year = np.random.randint(2010, current_year + 1)
            age = current_year - year
            
            # Realistic mileage based on age
            base_mileage = age * np.random.normal(15000, 5000)
            kilometers_driven = max(0, int(base_mileage + np.random.normal(0, 10000)))
            
            fuel_type = np.random.choice(fuel_types)
            
            # Price calculation with realistic factors
            base_price = {
                'BMW': 45000, 'Mercedes-Benz': 50000, 'Audi': 43000,
                'Volkswagen': 30000, 'Skoda': 25000, 'SEAT': 23000,
                'Porsche': 85000, 'MINI': 28000
            }[make]
            
            # Depreciation and mileage adjustments
            price = base_price
            price *= (0.85 ** age)  # Depreciation
            price *= max(0.3, 1 - (kilometers_driven / 300000))  # Mileage impact
            
            # Fuel type adjustments
            if fuel_type == 'Electric':
                price *= 1.1
            elif fuel_type == 'Hybrid':
                price *= 1.05
            elif fuel_type == 'Diesel':
                price *= 0.95
                
            # Add some randomness
            price *= np.random.normal(1, 0.15)
            price = max(5000, int(price))  # Minimum price floor
            
            data.append({
                'Make': make,
                'Model': model,
                'Year': year,
                'Kilometers_Driven': kilometers_driven,
                'Fuel_Type': fuel_type,
                'Selling_Price': price
            })
        
        return pd.DataFrame(data)
    
    def preprocess_data(self, df):
        """Clean and preprocess the dataset."""
        # Remove outliers
        df = df[(df['Selling_Price'] >= 3000) & (df['Selling_Price'] <= 200000)]
        
        # Create features
        current_year = 2024
        df['Car_Age'] = current_year - df['Year']
        df['Mileage_Per_Year'] = df['Kilometers_Driven'] / (df['Car_Age'] + 1)
        
        # Remove extreme mileage outliers
        df = df[df['Kilometers_Driven'] <= 400000]
        
        return df
    
    def train_model(self):
        """Train the machine learning model."""
        try:
            print("Creating dataset and training model...")
            
            # Create and preprocess data
            df = self.create_sample_dataset()
            df = self.preprocess_data(df)
            
            # One-hot encoding
            df_encoded = pd.get_dummies(df, columns=['Make', 'Model', 'Fuel_Type'])
            
            # Separate features and target
            X = df_encoded.drop('Selling_Price', axis=1)
            y = df_encoded['Selling_Price']
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Train model
            self.model = RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
            self.model.fit(X_train, y_train)
            self.model_features = X.columns.tolist()
            
            # Evaluate model
            test_predictions = self.model.predict(X_test)
            test_mae = mean_absolute_error(y_test, test_predictions)
            test_r2 = r2_score(y_test, test_predictions)
            
            self.model_stats = {
                'dataset_size': len(df),
                'test_mae': test_mae,
                'test_r2': test_r2,
                'n_features': len(self.model_features)
            }
            
            self.is_trained = True
            
            print(f"Model trained successfully!")
            print(f"Dataset size: {len(df):,}")
            print(f"Test MAE: €{test_mae:,.0f}")
            print(f"R² Score: {test_r2:.3f}")
            
            return True, self.model_stats
            
        except Exception as e:
            print(f"Training failed: {e}")
            return False, str(e)
    
    def prepare_input_data(self, user_input):
        """Prepare user input for prediction."""
        if not self.is_trained:
            return None
            
        # Calculate features
        current_year = datetime.now().year
        car_age = current_year - int(user_input['year'])
        mileage_per_year = int(user_input['kilometers']) / (car_age + 1)
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'Year': [int(user_input['year'])],
            'Kilometers_Driven': [int(user_input['kilometers'])],
            'Car_Age': [car_age],
            'Mileage_Per_Year': [mileage_per_year]
        })
        
        # Add all categorical features as zeros
        for feature in self.model_features:
            if feature not in input_data.columns:
                input_data[feature] = 0
        
        # Set appropriate categorical values to 1
        make_col = f"Make_{user_input['make']}"
        model_col = f"Model_{user_input['model']}"
        fuel_col = f"Fuel_Type_{user_input['fuel_type']}"
        
        if make_col in input_data.columns:
            input_data[make_col] = 1
        if model_col in input_data.columns:
            input_data[model_col] = 1
        if fuel_col in input_data.columns:
            input_data[fuel_col] = 1
        
        # Reorder columns
        input_data = input_data[self.model_features]
        
        return input_data
    
    def predict_price(self, user_input):
        """Predict car price."""
        if not self.is_trained:
            return None
            
        input_data = self.prepare_input_data(user_input)
        if input_data is None:
            return None
            
        predicted_price = self.model.predict(input_data)[0]
        return max(3000, int(predicted_price))
    
    def generate_ai_report(self, user_input, predicted_price):
        """Generate AI-powered valuation report."""
        price_min = int(predicted_price * 0.9)
        price_max = int(predicted_price * 1.1)
        
        car_age = datetime.now().year - int(user_input['year'])
        expected_mileage = car_age * 15000
        actual_mileage = int(user_input['kilometers'])
        
        # Assess mileage
        if actual_mileage < expected_mileage * 0.8:
            mileage_desc = "exceptionally low mileage"
            mileage_impact = "positively"
        elif actual_mileage < expected_mileage * 1.2:
            mileage_desc = "reasonable mileage"
            mileage_impact = "appropriately"
        else:
            mileage_desc = "higher mileage"
            mileage_impact = "accordingly"
        
        # Fuel type assessment
        fuel_benefits = {
            'Electric': "environmentally friendly electric powertrain adds significant value",
            'Hybrid': "efficient hybrid technology enhances market appeal",
            'Diesel': "proven diesel efficiency remains popular in the market",
            'Petrol': "reliable petrol engine offers broad market appeal"
        }
        
        fuel_desc = fuel_benefits.get(user_input['fuel_type'], "reliable powertrain")
        
        report = f"""Thank you for using our AI-powered car valuation system for your {user_input['year']} {user_input['make']} {user_input['model']}.

Our comprehensive market analysis places your vehicle's estimated value at €{predicted_price:,}, with a competitive range of €{price_min:,} to €{price_max:,}. This assessment reflects your car's {mileage_desc} at {actual_mileage:,} kilometers, which impacts the valuation {mileage_impact}.

Key factors influencing this valuation include your {car_age}-year-old {user_input['make']} {user_input['model']}'s strong market position, combined with its {fuel_desc}. The current automotive market shows consistent demand for this particular make and model combination.

We recommend getting a professional inspection from a qualified automotive specialist who can provide a personalized final offer after examining your vehicle's unique condition and features.

This AI-powered system provides market-based estimates using machine learning analysis of automotive data."""
        
        return report

# Initialize the car valuator
valuator = CarValuator()

# Car data for dropdowns
CAR_DATA = {
    'BMW': ['3 Series', '5 Series', 'X3', 'X5', '1 Series', 'X1', 'X4', '7 Series'],
    'Mercedes-Benz': ['C-Class', 'E-Class', 'GLC', 'A-Class', 'S-Class', 'GLA', 'GLE'],
    'Audi': ['A4', 'A6', 'Q5', 'A3', 'Q3', 'A1', 'Q7', 'A8'],
    'Volkswagen': ['Golf', 'Passat', 'Tiguan', 'Polo', 'T-Roc', 'Arteon', 'T-Cross'],
    'Skoda': ['Octavia', 'Superb', 'Karoq', 'Fabia', 'Kodiaq', 'Scala', 'Kamiq'],
    'SEAT': ['Leon', 'Ibiza', 'Ateca', 'Arona', 'Tarraco', 'Toledo'],
    'Porsche': ['911', 'Cayenne', 'Macan', 'Panamera', 'Taycan', '718'],
    'MINI': ['Cooper', 'Countryman', 'Clubman', 'Convertible', 'Electric']
}

FUEL_TYPES = ['Petrol', 'Diesel', 'Electric', 'Hybrid']

@app.route('/')
def index():
    """Home page with the valuation form."""
    years = list(range(2024, 1999, -1))
    return render_template('index.html', 
                         car_data=CAR_DATA, 
                         fuel_types=FUEL_TYPES,
                         years=years,
                         is_trained=valuator.is_trained,
                         model_stats=valuator.model_stats)

@app.route('/train_model', methods=['POST'])
def train_model():
    """Train the machine learning model."""
    success, result = valuator.train_model()
    
    if success:
        return jsonify({
            'success': True, 
            'message': 'Model trained successfully!',
            'stats': result
        })
    else:
        return jsonify({
            'success': False, 
            'message': f'Training failed: {result}'
        })

@app.route('/api/models/<make>')
def get_models(make):
    """API endpoint to get models for a specific make."""
    return jsonify(CAR_DATA.get(make, []))

@app.route('/predict', methods=['POST'])
def predict():
    """Handle the prediction request and generate results."""
    try:
        if not valuator.is_trained:
            return render_template('index.html', 
                                 car_data=CAR_DATA, 
                                 fuel_types=FUEL_TYPES,
                                 years=list(range(2024, 1999, -1)),
                                 error="Please train the model first before making predictions.",
                                 is_trained=False,
                                 model_stats={})
        
        # Get form data
        user_input = {
            'make': request.form.get('make'),
            'model': request.form.get('model'),
            'year': request.form.get('year'),
            'kilometers': request.form.get('kilometers'),
            'fuel_type': request.form.get('fuel_type')
        }
        
        # Validate input
        if not all(user_input.values()):
            years = list(range(2024, 1999, -1))
            return render_template('index.html', 
                                 car_data=CAR_DATA, 
                                 fuel_types=FUEL_TYPES,
                                 years=years,
                                 error="Please fill in all fields.",
                                 is_trained=valuator.is_trained,
                                 model_stats=valuator.model_stats,
                                 form_data=user_input)
        
        # Validate numeric inputs
        try:
            kilometers = int(user_input['kilometers'])
            year = int(user_input['year'])
            if kilometers < 0 or kilometers > 500000:
                raise ValueError("Invalid kilometers")
            if year < 2000 or year > 2024:
                raise ValueError("Invalid year")
        except ValueError:
            years = list(range(2024, 1999, -1))
            return render_template('index.html', 
                                 car_data=CAR_DATA, 
                                 fuel_types=FUEL_TYPES,
                                 years=years,
                                 error="Please enter valid numeric values.",
                                 is_trained=valuator.is_trained,
                                 model_stats=valuator.model_stats,
                                 form_data=user_input)
        
        # Make prediction
        predicted_price = valuator.predict_price(user_input)
        
        if predicted_price is None:
            years = list(range(2024, 1999, -1))
            return render_template('index.html', 
                                 car_data=CAR_DATA, 
                                 fuel_types=FUEL_TYPES,
                                 years=years,
                                 error="Prediction failed. Please try again.",
                                 is_trained=valuator.is_trained,
                                 model_stats=valuator.model_stats,
                                 form_data=user_input)
        
        # Generate AI report
        ai_report = valuator.generate_ai_report(user_input, predicted_price)
        
        # Calculate price range
        price_min = int(predicted_price * 0.9)
        price_max = int(predicted_price * 1.1)
        
        # Calculate additional metrics
        car_age = 2024 - int(user_input['year'])
        mileage_per_year = int(user_input['kilometers']) / (car_age + 1) if car_age > 0 else int(user_input['kilometers'])
        
        return render_template('result.html', 
                             user_input=user_input,
                             predicted_price=predicted_price,
                             price_min=price_min,
                             price_max=price_max,
                             ai_report=ai_report,
                             car_age=car_age,
                             mileage_per_year=int(mileage_per_year),
                             model_stats=valuator.model_stats)
        
    except Exception as e:
        print(f"Error in prediction: {e}")
        years = list(range(2024, 1999, -1))
        return render_template('index.html', 
                             car_data=CAR_DATA, 
                             fuel_types=FUEL_TYPES,
                             years=years,
                             error="An unexpected error occurred. Please try again.",
                             is_trained=valuator.is_trained,
                             model_stats=valuator.model_stats)

@app.route('/new_valuation')
def new_valuation():
    """Start a new valuation."""
    return redirect(url_for('index'))

def find_free_port():
    """Find a free port to run the Flask app."""
    import socket
    ports_to_try = [5000, 5001, 5002, 8000, 8080, 3000]
    
    for port in ports_to_try:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('localhost', port))
                return port
        except OSError:
            continue
    
    # If all common ports are taken, use a random one
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('localhost', 0))
        return s.getsockname()[1]

if __name__ == '__main__':
    # Find available port
    port = find_free_port()
    
    print("🚗 AI Car Valuator")
    print("=" * 50)
    if not valuator.is_trained:
        print("⚠️  Model not trained. Please train the model first using the web interface.")
    print("🌐 Starting Flask server...")
    
    if port != 5000:
        print(f"ℹ️  Note: Using port {port} because 5000 is in use (likely AirPlay)")
    print("=" * 50)
    
    try:
        app.run(debug=True, host='0.0.0.0', port=port)
    except OSError as e:
        print(f"❌ Error starting server: {e}")
        print("💡 Try running with: python app.py")
        print("   Or disable AirPlay Receiver in System Preferences")