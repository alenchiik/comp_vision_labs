import argparse
import hashlib
import random
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import requests
from bs4 import BeautifulSoup
from PIL import Image

from config import DATASET_DIR, IMAGES_PER_CLASS, NUM_CLASSES

BASE_URL = "https://eda.rambler.ru"

CATEGORIES = {
    "salads": "https://eda.rambler.ru/recepty/salaty",
    "stocks": "https://eda.rambler.ru/recepty/bulony",
    "porridge": "https://eda.rambler.ru/recepty/kashi",
    "fried eggs": "https://eda.rambler.ru/recepty/yaichnica",
    "syrniki": "https://eda.rambler.ru/recepty/syrniki",
    "draniki": "https://eda.rambler.ru/recepty/draniki",
    "drinks": "https://eda.rambler.ru/recepty/napitki",
    "ruletiki": "https://eda.rambler.ru/recepty/ruletiki",
    "tartar": "https://eda.rambler.ru/recepty/tartar",
    "kanape": "https://eda.rambler.ru/recepty/kanape",
    "takos": "https://eda.rambler.ru/recepty/takos",
    "kesadilja": "https://eda.rambler.ru/recepty/kesadilja",
    "blyuda_s_farshem": "https://eda.rambler.ru/recepty/blyuda-s-farshem",
    "zuljen": "https://eda.rambler.ru/recepty/zuljen",
    "sousy_marinady": "https://eda.rambler.ru/recepty/sousy-marinady",
    "gamburger": "https://eda.rambler.ru/recepty/gamburger",
    "zakritij_buterbrod": "https://eda.rambler.ru/recepty/zakritij-buterbrod",
    "hot_dog": "https://eda.rambler.ru/recepty/hot-dog",
    "panini": "https://eda.rambler.ru/recepty/panini",
    "krok_madam": "https://eda.rambler.ru/recepty/krok-madam",
    "krok_mesje": "https://eda.rambler.ru/recepty/krok-mesje",
    "spratt_buterbrod": "https://eda.rambler.ru/recepty/spratt-buterbrod",
    "red_caviar_buterbrod": "https://eda.rambler.ru/recepty/red-caviar-buterbrod",
    "risotto_s_ovoshcami": "https://eda.rambler.ru/recepty/risotto-s-ovoshcami",
    "no_rise_risotto": "https://eda.rambler.ru/recepty/no-rise-risotto",
    "risotto_s_moreproduktami": "https://eda.rambler.ru/recepty/risotto-s-moreproduktami",
    "steik": "https://eda.rambler.ru/recepty/steik",
    "pjure": "https://eda.rambler.ru/recepty/pjure",
    "shashlyk": "https://eda.rambler.ru/recepty/shashlyk",
    "byuda_iz_ryby": "https://eda.rambler.ru/recepty/byuda-iz-ryby",
    "rolli": "https://eda.rambler.ru/recepty/rolli",
    "plov": "https://eda.rambler.ru/recepty/plov",
    "vareniki": "https://eda.rambler.ru/recepty/vareniki",
    "lazanja": "https://eda.rambler.ru/recepty/lazanja",
    "frikadeljki": "https://eda.rambler.ru/recepty/frikadeljki",
    "v_gorshochkah": "https://eda.rambler.ru/recepty/v-gorshochkah",
    "perec_farshirovannij": "https://eda.rambler.ru/recepty/perec-farshirovannij",
    "peljmeni": "https://eda.rambler.ru/recepty/peljmeni",
    "sote": "https://eda.rambler.ru/recepty/sote",
    "paelja": "https://eda.rambler.ru/recepty/paelja",
    "graten": "https://eda.rambler.ru/recepty/graten",
    "ratatuj": "https://eda.rambler.ru/recepty/ratatuj",
    "shaurma": "https://eda.rambler.ru/recepty/shaurma",
    "befstroganov": "https://eda.rambler.ru/recepty/befstroganov",
    "eskalop": "https://eda.rambler.ru/recepty/eskalop",
    "kutja": "https://eda.rambler.ru/recepty/kutja",
    "rostbif": "https://eda.rambler.ru/recepty/rostbif",
    "musaka": "https://eda.rambler.ru/recepty/musaka",
    "marinady_dlya_shashlyka": "https://eda.rambler.ru/recepty/marinady-dlya-shashlyka",
    "chahohbili": "https://eda.rambler.ru/recepty/chahohbili",
    "deruni": "https://eda.rambler.ru/recepty/deruni",
}
used_hashes = set()

def get_image_hash(img):
    img_small = img.resize((8, 8)).convert("L")
    pixels = np.array(img_small)
    bits = pixels > pixels.mean()
    return hashlib.md5(bits.tobytes()).hexdigest()

def is_bad_image(img):
    width, height = img.size
    if width < 250 or height < 180:
        return True
    ratio = width / height
    if ratio > 2.7 or ratio < 0.35:
        return True
    return np.array(img).std() < 15

def request_url(url):
    return requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})

def download_image(img_url, save_path):
    try:
        response = request_url(img_url)
        if response.status_code != 200:
            return False

        img = Image.open(BytesIO(response.content)).convert("RGB")
        if is_bad_image(img):
            return False

        img_hash = get_image_hash(img)
        if img_hash in used_hashes:
            return False

        used_hashes.add(img_hash)
        img.save(save_path, "JPEG", quality=95)
        return True
    except Exception:
        return False

def extract_recipe_links(html):
    soup = BeautifulSoup(html, "html.parser")
    links = set()
    for link in soup.find_all("a", href=True):
        href = link["href"]
        if "/recepty/" in href:
            full_url = urljoin(BASE_URL, href)
            if full_url.count("/") > 4:
                links.add(full_url)
    return list(links)

def extract_main_image_from_recipe(recipe_url):
    try:
        response = request_url(recipe_url)
        if response.status_code != 200:
            return None

        soup = BeautifulSoup(response.text, "html.parser")
        meta = soup.find("meta", property="og:image")
        if meta and meta.get("content"):
            return meta["content"]
    except Exception:
        return None
    return None

def scrape_category(class_name, category_url, dataset_dir, images_per_class):
    folder = Path(dataset_dir) / class_name
    folder.mkdir(parents=True, exist_ok=True)

    existing_images = list(folder.glob("*.jpg"))
    if len(existing_images) >= images_per_class:
        print(f"[SKIP] {class_name}: already has {len(existing_images)} images")
        return

    print(f"\n[INFO] {class_name}")
    downloaded = len(existing_images)
    recipe_links = []

    for page in range(1, 10):
        url = category_url if page == 1 else f"{category_url}?page={page}"
        try:
            response = request_url(url)
            recipe_links.extend(extract_recipe_links(response.text))
            time.sleep(random.uniform(0.3, 0.8))
        except Exception:
            continue

    recipe_links = list(dict.fromkeys(recipe_links))
    for recipe_url in recipe_links:
        if downloaded >= images_per_class:
            break

        img_url = extract_main_image_from_recipe(recipe_url)
        if not img_url:
            continue

        save_path = folder / f"{class_name}_{downloaded}.jpg"
        if download_image(img_url, save_path):
            downloaded += 1
            print(f"  {downloaded}/{images_per_class}")
            time.sleep(random.uniform(0.2, 0.6))

    print(f"[DONE] {class_name}: {downloaded}")


def scrape_dataset(dataset_dir=DATASET_DIR, num_classes=NUM_CLASSES, images_per_class=IMAGES_PER_CLASS):
    Path(dataset_dir).mkdir(parents=True, exist_ok=True)
    selected_categories = list(CATEGORIES.items())[:num_classes]
    for class_name, url in selected_categories:
        scrape_category(class_name, url, dataset_dir, images_per_class)

def parse_args():
    parser = argparse.ArgumentParser(description="Download Rambler food image dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    parser.add_argument("--images-per-class", type=int, default=IMAGES_PER_CLASS)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    scrape_dataset(args.dataset_dir, args.num_classes, args.images_per_class)

