from pathlib import Path
from fractions import Fraction
import math
import subprocess
import re

import cv2
import numpy as np
from PIL import Image, ExifTags
import matplotlib.pyplot as plt


FOLDER = r"C:\projects\comp_vision\stabilization\photos"
OUTPUT_FOLDER = r"C:\projects\comp_vision\stabilization\stabilized_photos_crop_04"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_images(folder):
    return sorted([p for p in Path(folder).iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS])


def get_exif_dict(img):
    exif = img.getexif()
    if not exif:
        return {}
    return {ExifTags.TAGS.get(tag_id, tag_id): value for tag_id, value in exif.items()}


def exposure_to_seconds(value):
    if value is None:
        return None
    try:
        if isinstance(value, tuple) and len(value) == 2:
            return float(value[0]) / float(value[1])
        if isinstance(value, str):
            value = value.strip().replace(",", ".")
            if "/" in value:
                return float(Fraction(value))
            return float(value)
        return float(value)
    except Exception:
        return None


def read_exposure_from_exif(path):
    try:
        with Image.open(path) as img:
            exif = get_exif_dict(img)
        return exposure_to_seconds(exif.get("ExposureTime"))
    except Exception:
        return None


def parse_windows_exposure(text):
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


def read_exposure_from_windows(path):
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
        return parse_windows_exposure(result.stdout.strip())
    except Exception:
        return None


def read_exposure_time(path):
    shutter = read_exposure_from_exif(path)
    if shutter is not None:
        return shutter, "EXIF"

    shutter = read_exposure_from_windows(path)
    if shutter is not None:
        return shutter, "Windows"

    return None, "Not found"


def format_shutter(seconds):
    if seconds is None:
        return "нет данных"
    if seconds >= 1:
        return f"{seconds:.3f} s"

    denominator = round(1 / seconds)
    if denominator != 0 and abs(seconds - 1 / denominator) < 1e-6:
        return f"1/{denominator}"

    return f"{seconds:.5f} s"


def load_image_rgb(path):
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        return np.asarray(rgb, dtype=np.float32)


def extract_center_patch(image_array, patch_ratio=0.08):
    h, w = image_array.shape[:2]
    patch_size = int(min(h, w) * patch_ratio)

    cx, cy = w // 2, h // 2
    half = patch_size // 2

    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(w, x1 + patch_size)
    y2 = min(h, y1 + patch_size)

    return image_array[y1:y2, x1:x2]


def mean_brightness_rgb(image_array):
    r = image_array[:, :, 0]
    g = image_array[:, :, 1]
    b = image_array[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return float(np.mean(y))


def relative_ev_from_shutter(shutter_seconds, reference_seconds):
    return math.log2(shutter_seconds / reference_seconds)


def stabilize_images(image_paths, output_folder, crop_ratio=0.4):
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    reference_path = image_paths[0]
    reference = cv2.imread(str(reference_path))
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)

    h, w = reference.shape[:2]

    orb = cv2.ORB_create(nfeatures=3000)
    ref_kp, ref_des = orb.detectAndCompute(reference_gray, None)

    if ref_des is None:
        raise ValueError("На первом фото не найдено достаточно особых точек")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    stabilized_paths = []

    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = orb.detectAndCompute(gray, None)

        if des is None:
            print(f"Мало особых точек: {path.name}")
            continue

        matches = matcher.match(des, ref_des)
        matches = sorted(matches, key=lambda x: x.distance)
        good_matches = matches[:80]

        if len(good_matches) < 10:
            print(f"Мало совпадений: {path.name}")
            continue

        src_points = np.float32([kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_points = np.float32([ref_kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        matrix, mask = cv2.findHomography(src_points, dst_points, cv2.RANSAC, 5.0)

        if matrix is None:
            print(f"Не удалось стабилизировать: {path.name}")
            continue

        aligned = cv2.warpPerspective(img, matrix, (w, h))

        crop_w = int(w * crop_ratio)
        crop_h = int(h * crop_ratio)

        x1 = (w - crop_w) // 2
        y1 = (h - crop_h) // 2
        x2 = x1 + crop_w
        y2 = y1 + crop_h

        cropped = aligned[y1:y2, x1:x2]

        save_path = output_path / f"stabilized_{path.name}"
        cv2.imwrite(str(save_path), cropped)

        stabilized_paths.append(save_path)

    return stabilized_paths


def analyze_series(image_paths, patch_ratio=0.08):
    records = []

    for path in image_paths:
        image_array = load_image_rgb(path)
        patch = extract_center_patch(image_array, patch_ratio)

        brightness = mean_brightness_rgb(patch)
        log_brightness = math.log10(brightness + 1e-9)

        original_name = path.name.replace("stabilized_", "")
        original_path = Path(FOLDER) / original_name

        if original_path.exists():
            shutter_seconds, source = read_exposure_time(original_path)
        else:
            shutter_seconds, source = read_exposure_time(path)

        if shutter_seconds is None:
            print(f"Нет выдержки: {path.name}")
            continue

        records.append({
            "file": path.name,
            "shutter_seconds": shutter_seconds,
            "shutter_label": format_shutter(shutter_seconds),
            "brightness": brightness,
            "log_brightness": log_brightness,
            "source": source
        })

    records.sort(key=lambda x: x["shutter_seconds"])

    ref_t = records[0]["shutter_seconds"]

    for r in records:
        r["ev_relative"] = relative_ev_from_shutter(r["shutter_seconds"], ref_t)

    return records


def plot_records(records, output_file, title):
    x = [r["ev_relative"] for r in records]
    y = [r["log_brightness"] for r in records]

    plt.figure(figsize=(11, 7))
    plt.plot(x, y, marker="o", linewidth=2)

    plt.xlabel("Относительный EV")
    plt.ylabel("log10(средней яркости)")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.show()


if __name__ == "__main__":
    image_paths = find_images(FOLDER)

    raw_records = analyze_series(image_paths)
    plot_records(
        raw_records,
        "plot_before_stabilization_crop04.png",
        "До стабилизации: log10(яркости) от EV"
    )

    stabilized_paths = stabilize_images(
        image_paths,
        OUTPUT_FOLDER,
        crop_ratio=0.4
    )

    stabilized_records = analyze_series(stabilized_paths)
    plot_records(
        stabilized_records,
        "plot_after_stabilization_crop04.png",
        "После стабилизации: log10(яркости) от EV"
    )

    print("Готово.")
    print("Стабилизированные фото:", OUTPUT_FOLDER)
    print("График до:", "plot_before_stabilization_crop04.png")
    print("График после:", "plot_after_stabilization_crop04.png")