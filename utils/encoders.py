import joblib

protocol_encoder = joblib.load("models/protocol_encoder.pkl")
service_encoder = joblib.load("models/service_encoder.pkl")
flag_encoder = joblib.load("models/flag_encoder.pkl")