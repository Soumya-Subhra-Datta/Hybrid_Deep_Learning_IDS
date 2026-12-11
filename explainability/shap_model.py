import os
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# ======================================================
# Create Output Folder
# ======================================================

os.makedirs("static/plots", exist_ok=True)

# ======================================================
# Load Dataset
# ======================================================

train = pd.read_csv("processed_dataset/train.csv")

# Convert labels
# 11 = Normal
# Others = Attack

train["label"] = train["label"].apply(
    lambda x: 0 if x == 11 else 1
)

# ======================================================
# Features
# ======================================================

X = train.drop(["label", "difficulty"], axis=1)

# ======================================================
# Normalize
# ======================================================

scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

# ======================================================
# Load CNN-LSTM Model
# ======================================================

model = load_model("models/cnn_lstm_model.keras")

print("=" * 60)
print("CNN-LSTM MODEL LOADED SUCCESSFULLY")
print("=" * 60)

# ======================================================
# Prediction Function
# ======================================================

def predict_fn(data):

    data = np.array(data)

    data = data.reshape(
        data.shape[0],
        data.shape[1],
        1
    )

    return model.predict(
        data,
        verbose=0
    )

# ======================================================
# Select Samples
# ======================================================

background = X_scaled[:20]

test_samples = X_scaled[20:25]

print("\nGenerating SHAP explanations...")
print("Please wait...")

# ======================================================
# SHAP Explainer
# ======================================================

explainer = shap.KernelExplainer(

    predict_fn,

    background

)

shap_values = explainer.shap_values(test_samples)

print("\nSHAP values generated successfully!")

# ======================================================
# Handle Binary Classification
# ======================================================

if isinstance(shap_values, list):

    values = shap_values[1]

elif len(shap_values.shape) == 3:

    values = shap_values[:, :, 1]

else:

    values = shap_values

# ======================================================
# SHAP Summary Plot
# ======================================================

plt.figure(figsize=(12, 8))

shap.summary_plot(

    values,

    test_samples,

    feature_names=X.columns.tolist(),

    show=False

)

plt.tight_layout()

plt.savefig(

    "static/plots/shap_summary.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()

print("\nSHAP Summary Plot Saved Successfully!")

print("Location : static/plots/shap_summary.png")

# ======================================================
# SHAP Bar Plot
# ======================================================

plt.figure(figsize=(10, 6))

shap.summary_plot(

    values,

    test_samples,

    feature_names=X.columns.tolist(),

    plot_type="bar",

    show=False

)

plt.tight_layout()

plt.savefig(

    "static/plots/shap_bar.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()

print("SHAP Feature Importance Bar Chart Saved!")

print("Location : static/plots/shap_bar.png")

print("\nAll Explainable AI outputs generated successfully!")