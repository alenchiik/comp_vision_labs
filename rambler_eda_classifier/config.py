from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "rambler_food_dataset"
MODEL_PATH = BASE_DIR / "rambler_food_classifier.pt"

SEED = 42

NUM_CLASSES = 50
IMAGES_PER_CLASS = 40

BATCH_SIZE = 16
EPOCHS = 12
LR = 3e-4
