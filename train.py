"""
Train the CNN on face-crop data.

Two ways to use this, depending on your dataset:

1) Single folder with real/ and fake/ subfolders (script does the
   train/validation split internally):
       python train.py --data processed --epochs 20

2) Already pre-split into separate train/ and validation/ folders, each
   containing real/ and fake/ (e.g. the Kaggle "dfdc faces of the train
   sample" dataset):
       python train.py --train_dir path/to/train --val_dir path/to/validation --epochs 20
"""
from pathlib import Path
import argparse
import tensorflow as tf
from model import build_cnn, IMG_SIZE


def load_datasets(data_dir, batch_size=32, val_split=0.2, seed=42):
    """Loads data from a single folder containing real/ and fake/ subfolders,
    splitting into train/validation internally."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        label_mode="binary",
        class_names=["real", "fake"],  # 0 = real, 1 = fake
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        label_mode="binary",
        class_names=["real", "fake"],
    )

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    return train_ds, val_ds


def load_presplit_datasets(train_dir, val_dir, batch_size=32, seed=42):
    """Loads data from separate train_dir/ and val_dir/, each containing
    real/ and fake/ subfolders — use this when your dataset already comes
    pre-split (e.g. the Kaggle 'dfdc faces of the train sample' dataset)."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        seed=seed,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        label_mode="binary",
        class_names=["real", "fake"],
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        seed=seed,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        label_mode="binary",
        class_names=["real", "fake"],
    )

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    return train_ds, val_ds


def compute_class_weights(data_dir):
    """Counts files in real/ and fake/ and returns weights that balance
    their influence during training."""
    real_count = len(list(Path(data_dir, "real").glob("*")))
    fake_count = len(list(Path(data_dir, "fake").glob("*")))
    total = real_count + fake_count
    weight_real = total / (2.0 * real_count)
    weight_fake = total / (2.0 * fake_count)
    print(f"Class counts -> real: {real_count}, fake: {fake_count}")
    print(f"Class weights -> real: {weight_real:.3f}, fake: {weight_fake:.3f}")
    return {0: weight_real, 1: weight_fake}  # 0=real, 1=fake


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="single folder with real/ and fake/ subfolders")
    parser.add_argument("--train_dir", default=None, help="pre-split train folder (has real/ and fake/)")
    parser.add_argument("--val_dir", default=None, help="pre-split validation folder (has real/ and fake/)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--out", default="models/deepfake_cnn.keras")
    args = parser.parse_args()

    if args.train_dir and args.val_dir:
        train_ds, val_ds = load_presplit_datasets(args.train_dir, args.val_dir, batch_size=args.batch_size)
        class_weights = compute_class_weights(args.train_dir)
    elif args.data:
        train_ds, val_ds = load_datasets(args.data, batch_size=args.batch_size)
        class_weights = compute_class_weights(args.data)
    else:
        parser.error("Provide either --data, or both --train_dir and --val_dir")

    model = build_cnn()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(args.out, save_best_only=True, monitor="val_auc", mode="max"),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )
    model.save(args.out)
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
