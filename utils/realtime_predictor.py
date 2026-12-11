import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("models/cnn_lstm_realtime.keras")

# Load scaler
scaler = joblib.load("models/scaler_realtime.pkl")

def predict_realtime(features):

    print("\n==============================")
    print("INPUT FEATURES")
    print(features)

    data = np.array(features).reshape(1, -1)

    print("\nBEFORE SCALING")
    print(data)

    scaled = scaler.transform(data)

    print("\nAFTER SCALING")
    print(scaled)

    scaled = scaled.reshape(1, scaled.shape[1], 1)

    prediction = model.predict(scaled, verbose=0)

    print("\nRAW MODEL OUTPUT")
    print(prediction)

    label = np.argmax(prediction)

    confidence = float(np.max(prediction)) * 100

    print("\nLABEL =", label)
    print("CONFIDENCE =", confidence)

    if label == 0:
        return "Normal", round(confidence,2)
    else:
        return "Attack", round(confidence,2)