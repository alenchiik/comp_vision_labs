"""Small adapter for reusing the Rambler food classifier from this lab."""

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER_DIR = PROJECT_ROOT / "rambler_eda_classifier"
CLASSIFIER_MODEL_PATH = CLASSIFIER_DIR / "rambler_food_classifier.pt"

if str(CLASSIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(CLASSIFIER_DIR))

_LOCAL_CONFIG = sys.modules.pop("config", None)
try:
    from classifier import load_checkpoint, predict_image  # noqa: E402
finally:
    if _LOCAL_CONFIG is not None:
        sys.modules["config"] = _LOCAL_CONFIG
    else:
        sys.modules.pop("config", None)
    if str(CLASSIFIER_DIR) in sys.path:
        sys.path.remove(str(CLASSIFIER_DIR))


_MODEL = None
_CLASS_NAMES = None


def load_classifier():
    global _MODEL, _CLASS_NAMES

    if not CLASSIFIER_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Classifier checkpoint not found: {CLASSIFIER_MODEL_PATH}. "
            "Train it or use image similarity search without classification."
        )

    if _MODEL is None or _CLASS_NAMES is None:
        _MODEL, _CLASS_NAMES = load_checkpoint(CLASSIFIER_MODEL_PATH)

    return _MODEL, _CLASS_NAMES


def predict_food_class(image_path: Path, top_k=3):
    model, class_names = load_classifier()
    return predict_image(model, image_path, class_names, top_k=top_k)
