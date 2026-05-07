import os
import pickle
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load models
model_path = os.path.join('models', 'model.pkl')
vectorizer_path = os.path.join('models', 'vectorizer.pkl')

if os.path.exists(model_path) and os.path.exists(vectorizer_path):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
else:
    model = None
    vectorizer = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not vectorizer:
        return jsonify({'error': 'Models not found. Please train the model first.'}), 500
    
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({'error': 'No text provided.'}), 400
        
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]
    
    # Get probabilities for each class
    probs = model.predict_proba(vec)[0]
    classes = model.classes_
    
    probabilities = {cls: round(prob * 100, 2) for cls, prob in zip(classes, probs)}
    
    return jsonify({
        'prediction': prediction,
        'probabilities': probabilities
    })

if __name__ == '__main__':
    app.run(debug=True, port=8080)
