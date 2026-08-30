import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Load dataset
file_path = 'training_data_cleaned.csv'  # Ensure the correct file extension
try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    raise FileNotFoundError(f"Dataset not found at {file_path}")

# Drop unnecessary columns (if any)
df = df.loc[:, ~df.columns.str.contains('Unnamed', case=False)]

# Extract symptom columns
symptom_columns = df.columns[:-1]  # All columns except the last one
X = df[symptom_columns]
y = df.iloc[:, -1]  # Disease label (last column)

# Train Naïve Bayes model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = MultinomialNB()
clf.fit(X_train, y_train)

# Save trained model
model_file = 'symptom_checker_model.pkl'
joblib.dump({'model': clf, 'symptoms': symptom_columns.tolist()}, model_file)

# Initialize Flask app
app = Flask(__name__)

# Load trained model
try:
    model_data = joblib.load(model_file)
    model = model_data['model']
    symptom_columns = model_data['symptoms']
except Exception as e:
    raise RuntimeError("Error loading the model: " + str(e))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    symptoms = data.get('symptoms', [])
    
    if not symptoms:
        return jsonify({'error': 'No symptoms provided'}), 400
    
    # Create input vector for model
    input_vector = np.zeros(len(symptom_columns))
    for symptom in symptoms:
        if symptom in symptom_columns:
            input_vector[symptom_columns.index(symptom)] = 1
    
    # Predict
    prediction = model.predict([input_vector])[0]
    confidence = model.predict_proba([input_vector]).max()
    
    return jsonify({'disease': prediction, 'confidence': round(float(confidence), 2)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

