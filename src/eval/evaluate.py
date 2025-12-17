import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from src.config.config import *

def load_validation_dataset():
    raw_val_ds = tf.keras.utils.image_dataset_from_directory(
        f"{PROCESSED_DATA_DIR}/val",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False
    )

    # Capture class names
    class_names = raw_val_ds.class_names
    val_ds = raw_val_ds.prefetch(tf.data.AUTOTUNE)

    return val_ds, class_names


def main():
    # Load validation dataset
    val_ds, class_names = load_validation_dataset()

    # Load trained model
    model = tf.keras.models.load_model(
        f"{MODEL_DIR}/trash_classifier.keras"
    )

    # Compile model
    model.compile(
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Evaluate loss & accuracy
    loss, acc = model.evaluate(val_ds)
    print(f"\n📊 Validation Loss: {loss:.4f}")
    print(f"📊 Validation Accuracy: {acc:.4f}")

    # Make predictions for metrics
    y_true = []
    y_pred = []

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    # Classification metrics
    print("\n📈 Classification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=class_names
    ))

    # Confusion matrix
    print("🧩 Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
