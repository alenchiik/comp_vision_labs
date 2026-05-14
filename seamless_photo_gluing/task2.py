import cv2
import numpy as np


def show_resized(window_name, img, max_width=1000, max_height=700):
    h, w = img.shape[:2]

    scale = min(max_width / w, max_height / h, 1.0)

    new_w = int(w * scale)
    new_h = int(h * scale)

    preview = cv2.resize(img, (new_w, new_h))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, preview)


def keep_largest_component(binary_mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )

    # если кроме фона ничего нет — возвращаем как есть
    if num_labels <= 1:
        return binary_mask

    # ищем самый большой объект
    largest_label = 1
    largest_area = stats[1, cv2.CC_STAT_AREA]

    for label in range(2, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area > largest_area:
            largest_area = area
            largest_label = label

    result = np.zeros_like(binary_mask)
    result[labels == largest_label] = 255

    return result


def create_water_mask(ocean):
    # переводим в HSV (там проще выделять цвета)
    hsv = cv2.cvtColor(ocean, cv2.COLOR_BGR2HSV)

    # диапазон цвета воды
    lower = np.array([70, 30, 30], dtype=np.uint8)
    upper = np.array([130, 255, 255], dtype=np.uint8)

    # выделяем пиксели, которые попадают в диапазон
    mask = cv2.inRange(hsv, lower, upper)

    # убираем мелкий шум
    kernel_small = np.ones((5, 5), np.uint8)
    kernel_big = np.ones((15, 15), np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_big, iterations=3)

    # оставляем только бухту (самый большой кусок)
    mask = keep_largest_component(mask)

    # чуть расширяем, чтобы края не обрезались
    mask = cv2.dilate(mask, kernel_big, iterations=1)

    return mask


def enhance_bikini_botom(img):
    img = img.astype(np.float32)

    # лёгкая коррекция каналов
    img[:, :, 0] *= 1.05  # синий
    img[:, :, 1] *= 0.98  # зелёный
    img[:, :, 2] *= 1.03  # красный

    # немного уменьшаем яркость
    img *= 0.88

    return np.clip(img, 0, 255).astype(np.uint8)


def shift_image_wrap(img, shift_x=0, shift_y=0):
    h, w = img.shape[:2]

    transform = np.float32([
        [1, 0, shift_x],
        [0, 1, shift_y]
    ])

    shifted = cv2.warpAffine(
        img,
        transform,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP  # ключевая штука!
    )

    return shifted


def main():
    ocean = cv2.imread("ocean.jpg")
    bikini_botom = cv2.imread("bikini_botom.jpg")

    if ocean is None:
        raise FileNotFoundError("Не найден ocean.jpg")
    if bikini_botom is None:
        raise FileNotFoundError("Не найден bikini_botom.jpg")

    h, w = ocean.shape[:2]

    bikini_botom = cv2.resize(bikini_botom, (w, h))

    # немного улучшаем цвета
    bikini_botom = enhance_bikini_botom(bikini_botom)

    # сдвигаем картинку вправо 
    shift_x = 250
    shift_y = 0
    bikini_botom = shift_image_wrap(bikini_botom, shift_x, shift_y)

    # делаем маску воды
    water_mask = create_water_mask(ocean)

    # ищем центр бухты
    ys, xs = np.where(water_mask > 0)

    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("Маска не нашлась, попробуй поменять HSV")

    center_x = int((xs.min() + xs.max()) / 2)
    center_y = int((ys.min() + ys.max()) / 2)
    center = (center_x, center_y)

    # делаем бесшовную вставку
    result = cv2.seamlessClone(
        bikini_botom,
        ocean,
        water_mask,
        center,
        cv2.NORMAL_CLONE
    )

    cv2.imwrite("mask.jpg", water_mask)
    cv2.imwrite("result.jpg", result)

    show_resized("Mask", water_mask)
    show_resized("Result", result)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()