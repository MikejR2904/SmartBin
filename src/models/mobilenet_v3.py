# src/models/mobilenet_v3.py

import tensorflow as tf
from tensorflow.keras import layers, models

def build_mobilenet_v3(
    input_shape=(224, 224, 3),
    num_classes=6, # Corresponds to TrashNet classes
    variant="small",   # We use small model as default for quicker inference
    trainable_base=False
):
    """
    Args:
        input_shape (tuple): Image shape
        num_classes (int): Number of trash classes
        variant (str): "small" or "large"
        trainable_base (bool): Fine-tune backbone if True
    """

    if variant == "small":
        base_model = tf.keras.applications.MobileNetV3Small(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet"
        )
    elif variant == "large":
        base_model = tf.keras.applications.MobileNetV3Large(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet"
        )
    else:
        raise ValueError("variant must be 'small' or 'large'")

    base_model.trainable = trainable_base

    inputs = layers.Input(shape=input_shape)
    x = tf.keras.applications.mobilenet_v3.preprocess_input(inputs)
    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax"
    )(x)

    model = models.Model(inputs, outputs)

    return model