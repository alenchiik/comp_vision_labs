from pathlib import Path
from fractions import Fraction
import math
import subprocess
import re
import numpy as np
from PIL import Image, ExifTags
import matplotlib.pyplot as plt

FOLDER = r"C:\projects\comp_vision\graph_ev\photos"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def find_images(folder: str):
    folder_path = Path(folder)

    files = [p for p in folder_path.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    return sorted(files)

def get_exif_dict(img: Image.Image):
    exif = img.getexif()
    if not exif:
        return {}

    return {ExifTags.TAGS.get(tag_id, tag_id): value for tag_id, value in exif.items()}


# переводим выдержку в секунды
def exposure_to_seconds(value):
    if value is None:
        return None

    try:
        if isinstance(value, tuple) and len(value) == 2:
            num, den = value
            return float(num) / float(den)

        if isinstance(value, str):
            value = value.strip().replace(",", ".")
            if "/" in value:
                return float(Fraction(value))
            return float(value)

        return float(value)
    except Exception:
        return None

def read_exposure_from_exif(path: Path):
    try:
        with Image.open(path) as img:
            exif = get_exif_dict(img)
        return exposure_to_seconds(exif.get("ExposureTime"))
    except Exception:
        return None

def parse_windows_exposure(text: str):
    if not text:
        return None

    text = text.strip().lower().replace(",", ".")
    text = text.replace("сек.", "").replace("сек", "").replace("sec", "").replace("s", "").strip()

    frac_match = re.search(r"(\d+)\s*/\s*(\d+)", text)
    if frac_match:
        num = int(frac_match.group(1))
        den = int(frac_match.group(2))
        if den != 0:
            return num / den

    num_match = re.search(r"(\d+(?:\.\d+)?)", text)
    if num_match:
        return float(num_match.group(1))

    return None


# читаем выдержку через Windows
def read_exposure_from_windows(path: Path):
    folder = str(path.parent)
    filename = path.name

    ps_script = rf"""
$folderPath = "{folder}"
$fileName = "{filename}"
$shell = New-Object -ComObject Shell.Application
$folder = $shell.Namespace($folderPath)
$file = $folder.ParseName($fileName)

$found = $null
for ($i = 0; $i -lt 400; $i++) {{
    $name = $folder.GetDetailsOf($null, $i)
    if ($name -match 'Exposure time|Время экспозиции|Выдержка') {{
        $found = $folder.GetDetailsOf($file, $i)
        break
    }}
}}

if ($found -ne $null) {{
    Write-Output $found
}}
"""

    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore"
        )
        value = result.stdout.strip()
        return parse_windows_exposure(value)
    except Exception:
        return None


def read_exposure_time(path: Path):
    shutter = read_exposure_from_exif(path)
    if shutter is not None:
        return shutter, "EXIF"

    shutter = read_exposure_from_windows(path)
    if shutter is not None:
        return shutter, "Windows"

    return None, "Not found"

def format_shutter(seconds: float):
    if seconds is None:
        return "нет данных"

    if seconds >= 1:
        return f"{seconds:.3f} s"

    denominator = round(1 / seconds)
    if denominator != 0 and abs(seconds - 1 / denominator) < 1e-6:
        return f"1/{denominator}"

    return f"{seconds:.5f} s"


# загружаем картинку как массив numpy
def load_image_rgb(path: Path):
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        array = np.asarray(rgb, dtype=np.float32)
    return array


# берём кусочек в центре (важно — всегда одно и то же место)
def extract_center_patch(image_array: np.ndarray, patch_ratio: float = 0.12):
    h, w = image_array.shape[:2]

    # размер кусочка (~12% картинки)
    patch_size = int(min(h, w) * patch_ratio)

    cx, cy = w // 2, h // 2
    half = patch_size // 2

    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(w, x1 + patch_size)
    y2 = min(h, y1 + patch_size)

    return image_array[y1:y2, x1:x2]


# считаем яркость
def mean_brightness_rgb(image_patch: np.ndarray):
    r = image_patch[:, :, 0]
    g = image_patch[:, :, 1]
    b = image_patch[:, :, 2]

    # стандартная формула яркости
    y = 0.299 * r + 0.587 * g + 0.114 * b

    return float(np.mean(y))


# считаем EV относительно самой тёмной картинки
def relative_ev_from_shutter(shutter_seconds: float, reference_seconds: float):
    return math.log2(shutter_seconds / reference_seconds)


# основной цикл обработки
def analyze_series(folder: str, patch_ratio: float = 0.12):
    image_paths = find_images(folder)

    if not image_paths:
        raise FileNotFoundError("В папке нет изображений")

    records = []
    missing_exposure = []

    for path in image_paths:
        # загружаем картинку
        image_array = load_image_rgb(path)

        # берём центр
        patch = extract_center_patch(image_array, patch_ratio)

        # считаем яркость
        brightness = mean_brightness_rgb(patch)

        # берём логарифм
        log_brightness = math.log10(brightness + 1e-9)

        # читаем выдержку
        shutter_seconds, source = read_exposure_time(path)

        if shutter_seconds is None:
            missing_exposure.append(path.name)

        # сохраняем всё в словарь
        records.append({
            "file": path.name,
            "shutter_seconds": shutter_seconds,
            "shutter_label": format_shutter(shutter_seconds),
            "brightness": brightness,
            "log_brightness": log_brightness,
            "source": source
        })

    if missing_exposure:
        print("\nНе удалось найти выдержку:")
        for name in missing_exposure:
            print(" -", name)
        raise ValueError("Нет данных по выдержке")

    # сортируем по выдержке
    records.sort(key=lambda x: x["shutter_seconds"])

    # берём первую как базовую (самая короткая выдержка)
    ref_t = records[0]["shutter_seconds"]

    # считаем EV
    for r in records:
        r["ev_relative"] = relative_ev_from_shutter(r["shutter_seconds"], ref_t)

    return records

def print_table(records):
    print(f"{'Файл':25} {'Выдержка':12} {'Яркость':14} {'log10(ярк.)':14} {'EV':10} {'Источник':10}")
    print("-" * 120)

    for r in records:
        print(
            f"{r['file'][:25]:25} "
            f"{r['shutter_label']:12} "
            f"{r['brightness']:<14.3f} "
            f"{r['log_brightness']:<14.4f} "
            f"{r['ev_relative']:<10.3f} "
            f"{r['source']:<10}"
        )
def plot_log_brightness_vs_ev(records, output_file="plot_ev.png"):
    x = [r["ev_relative"] for r in records]
    y = [r["log_brightness"] for r in records]
    labels = [r["shutter_label"] for r in records]

    plt.figure(figsize=(11, 7))
    plt.plot(x, y, marker="o", linewidth=2)

    for xi, yi, label in zip(x, y, labels):
        plt.annotate(label, (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

    plt.xlabel("Относительный EV")
    plt.ylabel("log10(средней яркости)")
    plt.title("Зависимость log10(яркости) от EV")

    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.show()

if __name__ == "__main__":
    records = analyze_series(FOLDER, patch_ratio=0.12)

    print_table(records)

    plot_log_brightness_vs_ev(records)

    print(" - plot_ev.png")