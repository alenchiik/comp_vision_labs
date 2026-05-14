from pathlib import Path
from fractions import Fraction
import math
import csv
import re
import subprocess

import cv2
import numpy as np
from PIL import Image, ExifTags
import matplotlib.pyplot as plt


INPUT_DIR = Path(r"C:\projects\comp_vision\lab3\photos")
RESULT_DIR = Path(r"C:\projects\comp_vision\lab3\result_akaze")
STABLE_DIR = RESULT_DIR / "aligned_images"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_images(folder: Path):
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])


def exif_to_dict(image):
    exif = image.getexif()
    if not exif:
        return {}
    return {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}


def parse_exposure(value):
    if value is None:
        return None

    try:
        if isinstance(value, tuple) and len(value) == 2:
            return float(value[0]) / float(value[1])

        value = str(value).strip().replace(",", ".")

        if "/" in value:
            return float(Fraction(value))

        return float(value)
    except Exception:
        return None


def read_exposure_exif(path: Path):
    try:
        with Image.open(path) as img:
            exif = exif_to_dict(img)
        return parse_exposure(exif.get("ExposureTime"))
    except Exception:
        return None


def parse_windows_value(text):
    if not text:
        return None

    text = text.lower().replace(",", ".")
    text = text.replace("сек.", "").replace("сек", "").replace("sec", "").replace("s", "")

    frac = re.search(r"(\d+)\s*/\s*(\d+)", text)
    if frac:
        a = int(frac.group(1))
        b = int(frac.group(2))
        if b != 0:
            return a / b

    num = re.search(r"(\d+(?:\.\d+)?)", text)
    if num:
        return float(num.group(1))

    return None


def read_exposure_windows(path: Path):
    ps_script = rf"""
$folderPath = "{path.parent}"
$fileName = "{path.name}"
$shell = New-Object -ComObject Shell.Application
$folder = $shell.Namespace($folderPath)
$file = $folder.ParseName($fileName)

for ($i = 0; $i -lt 400; $i++) {{
    $name = $folder.GetDetailsOf($null, $i)
    if ($name -match 'Exposure time|Время экспозиции|Выдержка') {{
        Write-Output $folder.GetDetailsOf($file, $i)
        break
    }}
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
        return parse_windows_value(result.stdout.strip())
    except Exception:
        return None


def read_exposure(path: Path):
    value = read_exposure_exif(path)
    if value is not None:
        return value

    return read_exposure_windows(path)


def exposure_label(seconds):
    if seconds is None:
        return "unknown"

    if seconds >= 1:
        return f"{seconds:.3f} s"

    den = round(1 / seconds)
    if den != 0:
        return f"1/{den}"

    return f"{seconds:.5f} s"


def calc_luminance(image_bgr):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return float(np.mean(luminance))


def center_fragment(image, scale=0.18):
    h, w = image.shape[:2]
    size = int(min(h, w) * scale)

    cx = w // 2
    cy = h // 2
    half = size // 2

    return image[cy - half:cy + half, cx - half:cx + half]


def ev_value(exposure, base_exposure):
    return math.log2(exposure / base_exposure)


def align_by_akaze(image_paths):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    STABLE_DIR.mkdir(parents=True, exist_ok=True)

    base_path = image_paths[0]
    base_img = cv2.imread(str(base_path))

    if base_img is None:
        raise RuntimeError("Не удалось открыть первое изображение")

    base_gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
    height, width = base_img.shape[:2]

    detector = cv2.AKAZE_create()
    base_points, base_desc = detector.detectAndCompute(base_gray, None)

    if base_desc is None:
        raise RuntimeError("На базовом изображении не найдены ключевые точки")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    saved_paths = []

    for path in image_paths:
        current = cv2.imread(str(path))

        if current is None:
            print("Не удалось открыть:", path.name)
            continue

        gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = detector.detectAndCompute(gray, None)

        if descriptors is None:
            print("Мало точек:", path.name)
            continue

        matches = matcher.knnMatch(descriptors, base_desc, k=2)

        good = []
        for pair in matches:
            if len(pair) < 2:
                continue

            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

        if len(good) < 8:
            print("Мало совпадений:", path.name)
            continue

        src = np.float32([keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([base_points[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        matrix, inliers = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=4
        )

        if matrix is None:
            print("Не удалось выровнять:", path.name)
            continue

        aligned = cv2.warpAffine(current, matrix, (width, height))

        # после выравнивания режем центральную часть
        crop = center_fragment(aligned, scale=0.55)

        output = STABLE_DIR / f"akaze_{path.name}"
        cv2.imwrite(str(output), crop)

        saved_paths.append(output)

    return saved_paths


def collect_measurements(image_paths, source_folder_for_exif=None, patch_scale=0.18):
    rows = []

    for path in image_paths:
        img = cv2.imread(str(path))

        if img is None:
            continue

        patch = center_fragment(img, scale=patch_scale)
        brightness = calc_luminance(patch)
        log_brightness = math.log10(brightness + 1e-9)

        if source_folder_for_exif is not None:
            original_name = path.name.replace("akaze_", "")
            original_path = source_folder_for_exif / original_name
        else:
            original_path = path

        exposure = read_exposure(original_path)

        if exposure is None:
            print("Не найдена выдержка:", path.name)
            continue

        rows.append({
            "file": path.name,
            "exposure": exposure,
            "label": exposure_label(exposure),
            "brightness": brightness,
            "log_brightness": log_brightness
        })

    rows.sort(key=lambda r: r["exposure"])

    if not rows:
        raise RuntimeError("Нет данных для построения графика")

    base_exposure = rows[0]["exposure"]

    for row in rows:
        row["ev"] = ev_value(row["exposure"], base_exposure)

    return rows


def average_same_ev(rows):
    groups = {}

    for row in rows:
        key = round(row["ev"], 4)

        if key not in groups:
            groups[key] = []

        groups[key].append(row)

    averaged = []

    for ev, items in groups.items():
        avg_log = sum(x["log_brightness"] for x in items) / len(items)
        avg_brightness = sum(x["brightness"] for x in items) / len(items)

        averaged.append({
            "ev": ev,
            "log_brightness": avg_log,
            "brightness": avg_brightness,
            "label": items[0]["label"],
            "count": len(items)
        })

    averaged.sort(key=lambda r: r["ev"])
    return averaged


def save_csv(raw_rows, stable_rows):
    csv_path = RESULT_DIR / "brightness_report.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")

        writer.writerow([
            "type",
            "file",
            "exposure",
            "exposure_label",
            "EV",
            "brightness",
            "log10_brightness"
        ])

        for r in raw_rows:
            writer.writerow([
                "before",
                r["file"],
                r["exposure"],
                r["label"],
                round(r["ev"], 4),
                round(r["brightness"], 4),
                round(r["log_brightness"], 4)
            ])

        for r in stable_rows:
            writer.writerow([
                "after",
                r["file"],
                r["exposure"],
                r["label"],
                round(r["ev"], 4),
                round(r["brightness"], 4),
                round(r["log_brightness"], 4)
            ])

    print("CSV сохранён:", csv_path)


def plot_before_after(raw_rows, stable_rows):
    raw_avg = average_same_ev(raw_rows)
    stable_avg = average_same_ev(stable_rows)

    x_raw = [r["ev"] for r in raw_avg]
    y_raw = [r["log_brightness"] for r in raw_avg]

    x_stable = [r["ev"] for r in stable_avg]
    y_stable = [r["log_brightness"] for r in stable_avg]

    plt.figure(figsize=(12, 7))

    plt.plot(x_raw, y_raw, marker="o", linewidth=2, label="До стабилизации")
    plt.plot(x_stable, y_stable, marker="s", linewidth=2, label="После стабилизации")

    plt.xlabel("Относительный EV")
    plt.ylabel("log10(средней яркости)")
    plt.title("Сравнение яркости до и после стабилизации изображений")

    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    output = RESULT_DIR / "comparison_before_after.png"
    plt.savefig(output, dpi=300)
    plt.show()

    print("График сохранён:", output)


def create_contact_sheet(image_paths, output_name):
    previews = []

    for path in image_paths[:12]:
        img = cv2.imread(str(path))
        if img is None:
            continue

        img = cv2.resize(img, (220, 160))
        previews.append(img)

    if not previews:
        return

    rows = []
    for i in range(0, len(previews), 4):
        row = previews[i:i + 4]

        while len(row) < 4:
            row.append(np.zeros_like(previews[0]))

        rows.append(np.hstack(row))

    sheet = np.vstack(rows)

    output = RESULT_DIR / output_name
    cv2.imwrite(str(output), sheet)

    print("Превью сохранено:", output)


def main():
    images = get_images(INPUT_DIR)

    if not images:
        raise RuntimeError("В папке нет изображений")

    print("Найдено изображений:", len(images))

    raw_rows = collect_measurements(
        images,
        source_folder_for_exif=None,
        patch_scale=0.18
    )

    aligned_images = align_by_akaze(images)

    stable_rows = collect_measurements(
        aligned_images,
        source_folder_for_exif=INPUT_DIR,
        patch_scale=0.18
    )

    save_csv(raw_rows, stable_rows)
    plot_before_after(raw_rows, stable_rows)

    create_contact_sheet(images, "preview_before.png")
    create_contact_sheet(aligned_images, "preview_after.png")

    print()
    print("Готово.")
    print("Папка результата:", RESULT_DIR)
    print("Стабилизированные изображения:", STABLE_DIR)


if __name__ == "__main__":
    main()