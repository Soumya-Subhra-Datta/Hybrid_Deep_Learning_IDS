import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical


# =====================================================
# Create Required Folders
# =====================================================

os.makedirs("models", exist_ok=True)
os.makedirs("static/plots", exist_ok=True)

# =====================================================
# Load Dataset
# =====================================================

train = pd.read_csv("processed_dataset/train.csv")

print("=" * 60)
print("Dataset Loaded Successfully")
print("=" * 60)

print("Dataset Shape :", train.shape)

# =====================================================
# Features & Labels
# =====================================================

X = train.drop(["label", "difficulty"], axis=1)

y = train["label"]

print("\nLabel Distribution")
print(y.value_counts())

# =====================================================
# Feature Scaling
# =====================================================

scaler = MinMaxScaler()

X = scaler.fit_transform(X)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("\nScaler Saved Successfully")

# =====================================================
# Reshape for CNN-LSTM
# =====================================================

X = X.reshape(X.shape[0], X.shape[1], 1)

# =====================================================
# Train Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

# =====================================================
# One Hot Encoding
# =====================================================

y_train_cat = to_categorical(y_train, num_classes=2)

y_test_cat = to_categorical(y_test, num_classes=2)

# =====================================================
# CNN-LSTM Model
# =====================================================

model = Sequential()

model.add(

    Conv1D(

        filters=64,

        kernel_size=3,

        activation="relu",

        input_shape=(X_train.shape[1], 1)

    )

)

model.add(

    MaxPooling1D(pool_size=2)

)

model.add(

    LSTM(64)

)

model.add(

    Dropout(0.30)

)

model.add(

    Dense(32, activation="relu")

)

model.add(

    Dense(2, activation="softmax")

)

model.compile(

    optimizer="adam",

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)

print("\n")

model.summary()

# =====================================================
# Train Model
# =====================================================

history = model.fit(

    X_train,

    y_train_cat,

    epochs=10,

    batch_size=64,

    validation_split=0.20,

    verbose=1

)

# =====================================================
# Evaluate
# =====================================================

prediction_probability = model.predict(

    X_test,

    verbose=0

)

prediction = np.argmax(

    prediction_probability,

    axis=1

)

print("\n==============================")
print("Accuracy")
print("==============================")

accuracy = accuracy_score(y_test, prediction)

print(accuracy)

print("\n==============================")
print("Classification Report")
print("==============================")

print(

    classification_report(

        y_test,

        prediction

    )

)

cm = confusion_matrix(

    y_test,

    prediction

)

print("\n==============================")
print("Confusion Matrix")
print("==============================")

print(cm)

# =====================================================
# Accuracy Graph
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(

    history.history["accuracy"],

    label="Training Accuracy",

    linewidth=2

)

plt.plot(

    history.history["val_accuracy"],

    label="Validation Accuracy",

    linewidth=2

)

plt.title("CNN-LSTM Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(

    "static/plots/accuracy.png",

    dpi=300

)

plt.close()

# =====================================================
# Loss Graph
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(

    history.history["loss"],

    label="Training Loss",

    linewidth=2

)

plt.plot(

    history.history["val_loss"],

    label="Validation Loss",

    linewidth=2

)

plt.title("CNN-LSTM Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(

    "static/plots/loss.png",

    dpi=300

)

plt.close()

# =====================================================
# Confusion Matrix
# =====================================================

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=["Normal", "Attack"]

)

disp.plot()

plt.tight_layout()

plt.savefig(

    "static/plots/confusion_matrix.png",

    dpi=300

)

plt.close()

# =====================================================
# ROC Curve
# =====================================================

fpr, tpr, threshold = roc_curve(

    y_test,

    prediction_probability[:,1]

)

roc_auc = auc(

    fpr,

    tpr

)

plt.figure(figsize=(7,6))

plt.plot(

    fpr,

    tpr,

    linewidth=2,

    label="AUC = %.4f" % roc_auc

)

plt.plot(

    [0,1],

    [0,1],

    'k--'

)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(

    "static/plots/roc_curve.png",

    dpi=300

)

plt.close()

print("\nPerformance Graphs Generated Successfully")

# =====================================================
# Save Model
# =====================================================

model.save(

    "models/cnn_lstm_model.keras"

)

print("\nCNN-LSTM Model Saved Successfully")

print("Scaler Saved Successfully")

print("\nFiles Generated")

print("--------------------------------")

print("models/cnn_lstm_model.keras")

print("models/scaler.pkl")

print("static/plots/accuracy.png")

print("static/plots/loss.png")

print("static/plots/confusion_matrix.png")

print("static/plots/roc_curve.png")

print("--------------------------------")