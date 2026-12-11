import pandas as pd
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LeakyReLU
from tensorflow.keras.optimizers import Adam

# -----------------------
# Load Dataset
# -----------------------

train = pd.read_csv("processed_dataset/train.csv")

# Binary labels
train["label"] = train["label"].apply(lambda x: 0 if x == 11 else 1)

# Keep only attack records
attack_data = train[train["label"] == 1]

# Remove label and difficulty
X = attack_data.drop(["label", "difficulty"], axis=1).values

feature_dim = X.shape[1]

print("Attack Samples:", X.shape[0])
print("Features:", feature_dim)

# -----------------------
# Generator
# -----------------------

generator = Sequential([
    Dense(64, input_dim=100),
    LeakyReLU(alpha=0.2),

    Dense(128),
    LeakyReLU(alpha=0.2),

    Dense(feature_dim, activation="tanh")
])

# -----------------------
# Discriminator
# -----------------------

discriminator = Sequential([
    Dense(128, input_dim=feature_dim),
    LeakyReLU(alpha=0.2),

    Dense(64),
    LeakyReLU(alpha=0.2),

    Dense(1, activation="sigmoid")
])

discriminator.compile(
    loss="binary_crossentropy",
    optimizer=Adam(0.0002),
    metrics=["accuracy"]
)

# -----------------------
# GAN
# -----------------------

discriminator.trainable = False

gan = Sequential([
    generator,
    discriminator
])

gan.compile(
    loss="binary_crossentropy",
    optimizer=Adam(0.0002)
)

# -----------------------
# Training
# -----------------------

epochs = 1000
batch_size = 64

for epoch in range(epochs):

    idx = np.random.randint(0, X.shape[0], batch_size)
    real = X[idx]

    noise = np.random.normal(0, 1, (batch_size, 100))
    fake = generator.predict(noise, verbose=0)

    discriminator.trainable = True

    discriminator.train_on_batch(real, np.ones((batch_size, 1)))
    discriminator.train_on_batch(fake, np.zeros((batch_size, 1)))

    discriminator.trainable = False

    gan.train_on_batch(noise, np.ones((batch_size, 1)))

    if epoch % 100 == 0:
        print(f"Epoch {epoch}/{epochs}")

# -----------------------
# Generate New Samples
# -----------------------

noise = np.random.normal(0, 1, (5000, 100))

generated = generator.predict(noise, verbose=0)

generated = pd.DataFrame(generated)

generated.to_csv(
    "processed_dataset/generated_attacks.csv",
    index=False
)

print("\nSynthetic attack samples generated successfully!")