from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load('vehicle_price_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form.to_dict()
    # Convert mileage and year to appropriate types
    data['mileage'] = float(data['mileage'])
    data['year'] = int(data['year'])
    
    input_df = pd.DataFrame([data])
    prediction = model.predict(input_df)[0]
    
    return render_template('index.html', prediction_text=f'Estimated Vehicle Price: ${prediction:,.22f}')

if __name__ == "__main__":
    app.run(debug=True)