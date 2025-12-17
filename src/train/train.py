import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.utils import class_weight
import numpy as np
from src.config.config import *
from src.models.registry import MODEL_REGISTRY

# Dataset loading
train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{PROCESSED_DATA_DIR}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{PROCESSED_DATA_DIR}/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

# Data Augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
])

train_ds = train_ds.map(lambda x, y: (data_augmentation(x), y),
    num_parallel_calls=tf.data.AUTOTUNE)

# Prefetch for performance
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# Compute class weights to handle class imbalance
y_train = np.concatenate([y.numpy() for x, y in train_ds], axis=0)
classes = np.argmax(y_train, axis=1)
weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(classes),
    y=classes
)
class_weights = {i: w for i, w in enumerate(weights)}

# Model selection via registry
model = MODEL_REGISTRY["mobilenet_v3_small"](
    input_shape=(*IMG_SIZE, 3),
    num_classes=NUM_CLASSES,
    trainable_base=False
)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Early stopping callback
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train classifier head
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[early_stop]
)

# Fine-tune entire model
for layer in model.layers[-20:]:  # Unfreeze last 20 layers
    layer.trainable = True

# Lower learning rate for fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[early_stop]
)

# Save model
model.save(f"{MODEL_DIR}/trash_classifier.keras")
print("✅ Training complete")