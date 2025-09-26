import joblib
import pandas as pd

# Load UCI model
uci_model_dict = joblib.load('uci_model.pkl')  # dict: {'model': trained_model, 'columns': feature_columns_list}
uci_model = uci_model_dict['models']
uci_columns = uci_model_dict['columns']

# Example input (you can change values)
uci_input = {
    'Age': 50,
    'Sex': 1,
    'Obesity': 0
}

def prepare_uci_input(input_dict, models, columns):
    df = pd.DataFrame([input_dict])
    
    # Fill missing columns with 0
    for col in columns:
        if col not in df.columns:
            df[col] = 0
    
    # Reorder columns to match training
    df = df[columns]
    return df

# Prepare input
X_uci = prepare_uci_input(uci_input, uci_model, uci_columns)

# Predict
uci_pred = uci_model.predict(X_uci)[0]

# Print result
print(f"UCI model predicts: {'Diabetes' if uci_pred==1 else 'No Diabetes'}")
