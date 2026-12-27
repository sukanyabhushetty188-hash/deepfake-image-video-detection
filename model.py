"""
CNN model for Deepfake Video & Image Detection System.
Binary classifier: REAL (0) vs FAKE (1), trained on face crops.
"""

import tensorflow as tf
from tensorflow.keras import layers, models


IMG_SIZE = 64  # face crops resized to 128x128


def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """Custom CNN — good baseline, trains fast, no pretrained weights needed."""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Rescaling(1.0 / 255),

        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(256, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),  # 1 = fake probability
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def build_transfer_model(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """Alternative: EfficientNetB0 transfer learning — better accuracy if you
    have a small dataset. Swap this in from train.py if the custom CNN
    underfits."""
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=input_shape
    )
    base.trainable = False

    model = models.Sequential([
        layers.Input(shape=input_shape),
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


if __name__ == "__main__":
    m = build_cnn()
    m.summary()
