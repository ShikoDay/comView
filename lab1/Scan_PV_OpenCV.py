
import os
import sys
import glob
import datetime
import cv2
import numpy as np

"""
Scan_PV_OpenCV.py
Обнаружение болезней листьев растений методами компьютерного зрения (OpenCV / HSV-анализ).

Алгоритм process_image:
  1. Считываем изображение.
  2. Строим маску здоровой зелёной ткани и исключаем её из анализа.
  3. Строим частные маски болезненных цветов (жёлтые, коричневые, тёмные, белёсые пятна).
  4. Объединяем, очищаем морфологически, ищем контуры.
  5. Фильтруем по площади (адаптивно к размеру изображения) и соотношению сторон.
  6. Отрисовываем результат и возвращаем изображение + метрику поражённости.

Запуск:
  python Scan_PV_OpenCV.py [папка_с_изображениями]
  По умолчанию используется ./images  (относительно расположения скрипта).
"""

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.tif")


def collect_images(folder: str) -> list[str]:
    """Возвращает отсортированный список путей ко всем изображениям в папке."""
    paths = []
    for ext in IMAGE_EXTENSIONS:
        paths.extend(glob.glob(os.path.join(folder, ext)))
        paths.extend(glob.glob(os.path.join(folder, ext.upper())))

    # Сортируем: сначала по числовому префиксу имени (если есть), затем лексикографически
    def sort_key(p):
        name = os.path.splitext(os.path.basename(p))[0]
        return (int(name), name) if name.isdigit() else (float("inf"), name)

    return sorted(set(paths), key=sort_key)


def build_disease_mask(hsv: np.ndarray) -> np.ndarray:
    """
    Строит бинарную маску подозрительных (поражённых) пикселей.

    Здоровая зелёная ткань явно исключается.
    Диапазоны V намеренно ограничены сверху, чтобы яркий жёлто-зелёный
    хлоротичный фон листа не сливался в один гигантский блоб и не
    превышал порог max_area — в результате чего пятна терялись.

    Целевые типы поражений:
      - тёмно-коричневые пятна   (альтернариоз, ранний фитофтороз)
      - коричнево-бурые очаги    (пятнистость, ржавчина, поздний некроз)
      - коричнево-красные пятна  (антракноз, поздняя гниль)
      - тёмные / чёрные пятна   (грибок, антракноз)
      - белёсые некротические участки (мучнистая роса, обесцвечивание)
    """
    # ── Здоровая зелень — исключаем из анализа ───────────────────────────────
    healthy_green = cv2.inRange(hsv, np.array([32, 45, 45]), np.array([92, 255, 255]))

    # ── Тёмно-коричневые пятна (Alternaria, ранний фитофтороз) ───────────────
    # H=5-30 (коричневый), S=100-235 (насыщенный), V=25-135 (тёмный)
    # V ≤ 135 отделяет тёмные очаги от ярко-жёлтого фона листа
    dark_brown = cv2.inRange(hsv, np.array([5, 100, 25]), np.array([30, 235, 135]))

    # ── Коричнево-бурые пятна (ржавчина, пятнистость, мучнистая роса) ────────
    # S ≥ 60 исключает бледный жёлтый фон; V ≤ 185 исключает яркий хлоротичный фон
    brown_disease = cv2.inRange(hsv, np.array([8, 60, 30]), np.array([30, 215, 185]))

    # ── Коричнево-красные пятна (антракноз, поздний некроз) ──────────────────
    brown_red = cv2.inRange(hsv, np.array([0, 60, 40]), np.array([12, 225, 200]))

    # ── Тёмные / чёрные пятна на листе (грибок, некроз) ─────────────────────
    # S ≥ 30 не даёт захватывать чисто-чёрный фон или тень камеры
    dark_spots = cv2.inRange(hsv, np.array([0, 30, 20]), np.array([180, 255, 80]))

    # ── Белёсые некротические зоны (мучнистая роса, обесцвечивание) ──────────
    # V ≤ 235 исключает зеркальные блики и чисто-белый фон
    pale_necrosis = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 52, 235]))

    # ── Объединяем, исключаем здоровую зелень ────────────────────────────────
    disease = dark_brown | brown_disease | brown_red | dark_spots | pale_necrosis
    disease = cv2.bitwise_and(disease, cv2.bitwise_not(healthy_green))

    return disease


def clean_mask(mask: np.ndarray, img_min_side: int = 256) -> np.ndarray:
    """
    Морфологическая очистка.

    Размер ядра масштабируется по меньшей стороне изображения.
    Для OPEN используется ядро на 2px меньше, чтобы не уничтожать
    мелкие, но реальные очаги болезни.
    """
    k_close = max(3, min(9, img_min_side // 40))   # ~5 для 256, ~7 для 512
    k_open  = max(3, k_close - 2)                  # всегда меньше, чем close

    ker_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    ker_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open,  k_open))

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker_c, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  ker_o, iterations=1)
    return mask


def imread_unicode(path: str) -> np.ndarray | None:
    """
    Читает изображение с поддержкой Unicode/кириллических путей.
    cv2.imread не поддерживает пути с не-ASCII символами на Windows,
    поэтому используем np.fromfile + cv2.imdecode.
    """
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def process_image(image_path: str) -> tuple[np.ndarray | None, float]:
    """
    Обрабатывает одно изображение.

    Возвращает:
      (result_image, affected_pct)  — изображение с отрисовкой и % поражённости (0–100).
      (None, 0.0)                   — если файл не удалось прочитать.
    """
    image = imread_unicode(image_path)
    if image is None:
        print(f"[ОШИБКА] Не удалось загрузить: {image_path}")
        return None, 0.0

    img_h, img_w = image.shape[:2]
    total_px = img_h * img_w

    # Адаптивные пороги площади контура (масштабируются под разрешение изображения)
    min_area = max(40, total_px * 0.0005)    # минимум ~0.05 % от площади
    max_area = total_px * 0.30               # максимум ~30 % (крупные очаги не отфильтруются)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    raw_mask = build_disease_mask(hsv)
    clean = clean_mask(raw_mask, img_min_side=min(img_h, img_w))

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result = image.copy()
    is_sick = False
    affected_area_px = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if not (min_area < area < max_area):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if h == 0:
            continue
        aspect_ratio = w / h
        if not (0.3 < aspect_ratio < 3.5):
            continue

        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.drawContours(result, [contour], 0, (255, 80, 0), 1)
        is_sick = True
        affected_area_px += int(area)

    affected_pct = affected_area_px / total_px * 100

    if is_sick:
        label = f"Disease detected! Affected: {affected_pct:.1f}%"
        color = (0, 0, 255)
    else:
        label = "Healthy leaf"
        color = (0, 200, 0)

    # Адаптивный масштаб шрифта: подбираем наибольший, при котором текст вписывается в ширину
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    font_scale = max(0.3, min(1.2, img_w / 600))
    max_text_w = img_w - 20
    while font_scale > 0.3:
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        if tw <= max_text_w:
            break
        font_scale = round(font_scale - 0.05, 2)
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)

    # Полупрозрачная подложка под текст для читаемости
    cv2.rectangle(result, (8, 8), (tw + 14, th + 16), (0, 0, 0), cv2.FILLED)
    cv2.putText(result, label, (10, th + 10), font, font_scale, color, thickness)

    return result, affected_pct


def main():
    # Папка с изображениями — аргумент командной строки или ./images рядом со скриптом
    if len(sys.argv) > 1:
        images_folder = sys.argv[1]
    else:
        images_folder = os.path.join(SCRIPT_DIR, "images")

    if not os.path.isdir(images_folder):
        print(f"[ОШИБКА] Папка не найдена: {images_folder}")
        sys.exit(1)

    image_paths = collect_images(images_folder)
    if not image_paths:
        print(f"[ОШИБКА] В папке нет изображений: {images_folder}")
        sys.exit(1)

    print(f"Найдено изображений: {len(image_paths)}  в  {images_folder}\n")

    output_dir = os.path.join(SCRIPT_DIR, "output")
    os.makedirs(output_dir, exist_ok=True)

    sick_count = 0
    for image_path in image_paths:
        result_image, affected_pct = process_image(image_path)
        if result_image is None:
            continue

        status = "БОЛЬНОЕ" if affected_pct > 0 else "здоровое"
        print(f"[{os.path.basename(image_path)}] {status}  —  поражено: {affected_pct:.1f}%")
        if affected_pct > 0:
            sick_count += 1

        # Сохранение результата
        base = os.path.splitext(os.path.basename(image_path))[0]
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(output_dir, f"{base}_processed_{ts}.jpg")
        # cv2.imwrite не поддерживает кириллические пути — используем imencode + tofile
        ok, buf = cv2.imencode(".jpg", result_image)
        if ok:
            buf.tofile(out_path)

        # Показ окна
        win_title = f"{os.path.basename(image_path)}  ({affected_pct:.1f}% affected)"
        cv2.imshow(win_title, result_image)
        cv2.waitKey(0)
        cv2.destroyWindow(win_title)

    cv2.destroyAllWindows()
    print(f"\nИтого: {sick_count} из {len(image_paths)} изображений с признаками болезни.")
    print(f"Результаты сохранены в: {output_dir}")


if __name__ == "__main__":
    main()
