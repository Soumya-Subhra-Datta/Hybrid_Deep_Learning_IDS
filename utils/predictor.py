import numpy as np
import pandas as pd
import joblib

from tensorflow.keras.models import load_model

# ===================================================
# Load Model
# ===================================================

model = load_model("models/cnn_lstm_model.keras")

# ===================================================
# Load Scaler
# ===================================================

scaler = joblib.load("models/scaler.pkl")

# ===================================================
# Feature Order (must match training)
# ===================================================

FEATURES = [
    'duration',
    'protocol_type',
    'service',
    'flag',
    'src_bytes',
    'dst_bytes',
    'land',
    'wrong_fragment',
    'urgent',
    'hot',
    'num_failed_logins',
    'logged_in',
    'num_compromised',
    'root_shell',
    'su_attempted',
    'num_root',
    'num_file_creations',
    'num_shells',
    'num_access_files',
    'num_outbound_cmds',
    'is_host_login',
    'is_guest_login',
    'count',
    'srv_count',
    'serror_rate',
    'srv_serror_rate',
    'rerror_rate',
    'srv_rerror_rate',
    'same_srv_rate',
    'diff_srv_rate',
    'srv_diff_host_rate',
    'dst_host_count',
    'dst_host_srv_count',
    'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate',
    'dst_host_srv_serror_rate',
    'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate'
]

# ===================================================
# Batch Prediction
# ===================================================

def predict_dataframe(df):

    df = df.copy()

    if "label" in df.columns:
        df = df.drop(columns=["label"])

    if "difficulty" in df.columns:
        df = df.drop(columns=["difficulty"])

    df = df[FEATURES]

    X = scaler.transform(df)

    X = X.reshape(X.shape[0], X.shape[1], 1)

    prediction = model.predict(X, verbose=0)

    results = []

    for pred in prediction:

        normal_prob = float(pred[0]) * 100
        attack_prob = float(pred[1]) * 100

        if attack_prob > normal_prob:
            label = "Attack"
            confidence = attack_prob
        else:
            label = "Normal"
            confidence = normal_prob

        results.append({

            "Prediction": label,

            "Confidence": round(confidence, 2),

            "Normal": round(normal_prob, 2),

            "Attack": round(attack_prob, 2)

        })

    return results


# ===================================================
# Single Prediction
# ===================================================

def predict_single(feature_dict):

    df = pd.DataFrame([feature_dict])

    df = df[FEATURES]

    X = scaler.transform(df)

    X = X.reshape(1, X.shape[1], 1)

    prediction = model.predict(X, verbose=0)

    cls = np.argmax(prediction)

    confidence = float(np.max(prediction)) * 100

    return (
        "Normal" if cls == 0 else "Attack",
        round(confidence, 2)
    )