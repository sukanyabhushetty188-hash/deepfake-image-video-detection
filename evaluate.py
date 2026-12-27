"""
Generate accuracy, precision, recall, F1, and a confusion matrix on the
validation set — for your project report / paper.

Usage:
    python evaluate.py --val_dir dfdc-data/validation
"""

import argparse
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

from model import IMG_SIZE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_dir", default="dfdc-data/validation")
    parser.add_argument("--model", default="models/deepfake_cnn.keras")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)

    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.val_dir,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=args.batch_size,
        label_mode="binary",
        class_names=["real", "fake"],
        shuffle=False,
    )

    y_true, y_prob = [], []
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0).flatten()
        y_prob.extend(preds)
        y_true.extend(labels.numpy().flatten())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=["real", "fake"], digits=4))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print("           pred_real  pred_fake")
    print(f"actual_real   {cm[0][0]:>6}     {cm[0][1]:>6}")
    print(f"actual_fake   {cm[1][0]:>6}     {cm[1][1]:>6}")

    # Save confusion matrix as an image for the report
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Purples")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["real", "fake"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["real", "fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                     color="white" if cm[i][j] > cm.max()/2 else "black", fontsize=14)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=150)
    print("\nSaved confusion_matrix.png")


if __name__ == "__main__":
    main()