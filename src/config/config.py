# Image / training
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15
NUM_CLASSES = 6

# Classes (TrashNet)
CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

# Paths
RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
MODEL_DIR = "models"