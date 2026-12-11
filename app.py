from flask import Flask, render_template, request
import pandas as pd
import os

# Prediction
from utils.predictor import predict_dataframe, predict_single

# Feature Template
from utils.feature_builder import FEATURE_TEMPLATE

# Encoders
from utils.encoders import (
    protocol_encoder,
    service_encoder,
    flag_encoder
)

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ==========================================
# HOME
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/batch")
def batch():
    return render_template("batch.html")


@app.route("/explainability")
def explainability():
    return render_template("explainability.html")



# ==========================================
# ABOUT
# ==========================================

@app.route("/about")
def about():
    return render_template("about.html")


# ==========================================
# BATCH PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return "No file uploaded."

    file = request.files["file"]

    if file.filename == "":
        return "Please choose a CSV file."

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    file.save(filepath)

    df = pd.read_csv(filepath)

    results = predict_dataframe(df)

    total = len(results)

    attack = sum(
        1 for r in results
        if r["Prediction"] == "Attack"
    )

    normal = total - attack

    return render_template(
        "result.html",
        results=results,
        total=total,
        attack=attack,
        normal=normal
    )


# ==========================================
# REAL-TIME PAGE
# ==========================================

@app.route("/realtime")
def realtime():

    return render_template(
        "realtime.html",
        protocols=protocol_encoder.classes_,
        services=service_encoder.classes_,
        flags=flag_encoder.classes_
    )


# ==========================================
# REAL-TIME PREDICTION
# ==========================================

@app.route("/realtime_predict", methods=["POST"])
def realtime_predict():

    protocol = protocol_encoder.transform(
        [request.form["protocol_type"]]
    )[0]

    service = service_encoder.transform(
        [request.form["service"]]
    )[0]

    flag = flag_encoder.transform(
        [request.form["flag"]]
    )[0]

    # Create complete feature dictionary
    features = FEATURE_TEMPLATE.copy()

    features["duration"] = float(request.form["duration"])
    features["protocol_type"] = protocol
    features["service"] = service
    features["flag"] = flag
    features["src_bytes"] = float(request.form["src_bytes"])
    features["dst_bytes"] = float(request.form["dst_bytes"])
    features["logged_in"] = float(request.form["logged_in"])
    features["count"] = float(request.form["count"])
    features["srv_count"] = float(request.form["srv_count"])
    features["dst_host_count"] = float(request.form["dst_host_count"])
    features["dst_host_srv_count"] = float(request.form["dst_host_srv_count"])
    features["dst_host_same_srv_rate"] = float(
        request.form["dst_host_same_srv_rate"]
    )

    prediction, confidence = predict_single(features)

    return render_template(
        "realtime.html",
        protocols=protocol_encoder.classes_,
        services=service_encoder.classes_,
        flags=flag_encoder.classes_,
        prediction=prediction,
        confidence=confidence
    )


# ==========================================
# PERFORMANCE
# ==========================================

@app.route("/performance")
def performance():

    return render_template(
        "performance.html",
        accuracy=99.28,
        precision=99.26,
        recall=99.30,
        f1score=99.28,
        train_records=125973,
        test_records=22544
    )


# ==========================================
# START APP
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)