import joblib
import pandas as pd

# Load EHR model
ehr_model = joblib.load('ehr_model.pkl')

# Example input (you can change values)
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

# Prepare input
X_ehr = prepare_ehr_input(ehr_input, ehr_model)

# Predict
ehr_pred = ehr_model.predict(X_ehr)[0]

# Print result
print(f"EHR model predicts: {'Diabetes' if ehr_pred==1 else 'No Diabetes'}")
