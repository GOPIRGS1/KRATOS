# app.py
from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# --- Load trained models ---
ehr_model = joblib.load('ehr_model.pkl')
mwd_model = joblib.load('mwd_model.pkl')
uci_model = joblib.load('uci_model.pkl')

# --- Prediction function ---
def predict_diabetes(input_data):
    """
    input_data: dict with keys for EHR, MWD, UCI features
    """
    # Extract and prepare data for each model
    X_ehr = pd.DataFrame([input_data['ehr']])
    X_mwd = pd.DataFrame([input_data['mwd']])
    X_uci = pd.DataFrame([input_data['uci']])

    # Get predictions from each model
    pred_ehr = ehr_model.predict(X_ehr)[0]
    pred_mwd = mwd_model.predict(X_mwd)[0]
    pred_uci = uci_model.predict(X_uci)[0]

    # Majority voting
    votes = [pred_ehr, pred_mwd, pred_uci]
    final_pred = 1 if sum(votes) >= 2 else 0

    return final_pred, votes

# --- API route ---
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        final_pred, individual_preds = predict_diabetes(data)
        response = {
            'final_prediction': int(final_pred),
            'individual_predictions': {
                'ehr': int(individual_preds[0]),
                'mwd': int(individual_preds[1]),
                'uci': int(individual_preds[2])
            }
        }
        return jsonify(response)
    except Exception as e:
        return jsonify({'error': str(e)})

# --- Run server ---
if __name__ == '__main__':
    app.run(debug=True)
