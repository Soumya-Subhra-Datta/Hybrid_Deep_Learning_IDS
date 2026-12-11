import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from utils.encoders import protocol_encoder, service_encoder, flag_encoder

# Rebuilt on Render by the training script during the build step
model = load_model("models/cnn_lstm_model.keras", compile=False)
scaler = joblib.load("models/scaler.pkl")

FEATURES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins',
    'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files',
    'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count',
    'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
    'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
]

ENCODERS = {
    "protocol_type": protocol_encoder,
    "service": service_encoder,
    "flag": flag_encoder,
}


def _predict(df):
    X = scaler.transform(df[FEATURES])
    X = X.reshape(X.shape[0], X.shape[1], 1)
    return model.predict(X, verbose=0)


def predict_dataframe(df):
    df = df[FEATURES].copy()

    # Encode text columns; already-numeric ones are left alone
    for col, encoder in ENCODERS.items():
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = encoder.transform(df[col])

    results = []
    for normal, attack in _predict(df):
        normal, attack = float(normal) * 100, float(attack) * 100
        results.append({
            "Prediction": "Attack" if attack > normal else "Normal",
            "Confidence": round(max(normal, attack), 2),
            "Normal": round(normal, 2),
            "Attack": round(attack, 2),
        })
    return results


def predict_single(feature_dict):
    probs = _predict(pd.DataFrame([feature_dict]))[0]
    label = "Normal" if np.argmax(probs) == 0 else "Attack"
    return label, round(float(np.max(probs)) * 100, 2)
