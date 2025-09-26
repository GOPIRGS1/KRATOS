import joblib
import pandas as pd

# -------------------------
# Load models
# -------------------------
ehr_model = joblib.load('ehr_model.pkl')
uci_model_dict = joblib.load('uci_model.pkl')  # dict: {'model': trained_model, 'columns': feature_columns_list}

# -------------------------
# Prepare EHR input (minimal)
# -------------------------
ehr_input = {
    'age': 45,
    'gender_Male': 1,
    'apacheadmissiondx_clean_diabetic ketoacidosis': 1
}

def prepare_ehr_input(input_dict, model):
    df = pd.DataFrame([input_dict])
    trained_cols = model.feature_names_in_
    
    # Fill missing columns with 0
    for col in trained_cols:
        if col not in df.columns:
            df[col] = 0
            
    # Reorder columns
    df = df[trained_cols]
    return df

X_ehr = prepare_ehr_input(ehr_input, ehr_model)
ehr_pred = ehr_model.predict(X_ehr)[0]

# -------------------------
# Prepare UCI input (minimal)
# -------------------------
uci_model = uci_model_dict['model']
uci_columns = uci_model_dict['columns']

uci_input = {
    'Age': 50,
    'Sex': 1,
    'Obesity': 0
}

X_uci = pd.DataFrame([uci_input])

# Fill missing columns automatically
for col in uci_columns:
    if col not in X_uci.columns:
        X_uci[col] = 0

# Keep only the trained columns in correct order
X_uci = X_uci[uci_columns]

uci_pred = uci_model.predict(X_uci)[0]

# -------------------------
# Combine predictions (majority vote)
# -------------------------
predictions = [ehr_pred, uci_pred]
diabetes_prediction = round(sum(predictions) / len(predictions))

# -------------------------
# Print result
# -------------------------
if diabetes_prediction == 1:
    print("The person is predicted to have diabetes.")
else:
    print("The person is predicted NOT to have diabetes.")
