"""
This file is kept as a short launcher for the lab.
Dataset scraping is now in: python scrape_dataset.py
Model training is now in: python classifier.py train
Prediction for one image is now in: python classifier.py predict 1.png
"""
from pathlib import Path
from config import MODEL_PATH

if __name__ == "__main__":
    print("The project is split into two programs now:")
    print("1) scrape_dataset.py  - collects the image dataset")
    print("2) classifier.py      - trains model and predicts image class")
    print()
    print("Examples:")
    print("  python scrape_dataset.py")
    print("  python classifier.py train")
    print("  python classifier.py predict 1.jpg")

