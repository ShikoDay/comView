import os

# Убираем лишние служебные сообщения TensorFlow при запуске
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import sys
import cv2
import numpy as np

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass


def imread_unicode(path: str):
    """
    Читает изображение с диска в формате BGR.
    Стандартный cv2.imread() на Windows ломается, если в пути есть кириллица.
    Обходим: читаем файл как сырые байты через numpy, потом декодируем.
    """
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
# Dense              — полносвязный слой
# Dropout            — случайное отключение нейронов (регуляризация)
# BatchNormalization — нормализует активации батча → устойчивее обучение
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# ─── Конфигурация ───────────────────────────────────────────────────────────────
# _HERE — папка, где лежит этот скрипт (lab2/)
_HERE = os.path.dirname(os.path.abspath(__file__))

IMG_SIZE = 100
DATASET_PATH   = os.path.normpath(os.path.join(_HERE, '..', 'dataset'))    # ../dataset/
CLASSIFIER_DIR = os.path.normpath(os.path.join(_HERE, '..', 'classifier')) # ../classifier/
BATCH_SIZE = 16         # маленький батч → больше шагов градиента за эпоху
EPOCHS = 200            # максимум; EarlyStopping остановит раньше
LEARNING_RATE = 1e-3    # стандартный Adam lr — подходит для небольшой сети

# Названия папок датасета = названия классов (2 класса → бинарная классификация)
CLASS_NAMES = ['bulldozer', 'yo-yo']  # метка 0 → bulldozer, метка 1 → yo-yo


# ─── Загрузка данных ────────────────────────────────────────────────────────────
def load_images(dataset_path):
    """
    Обходит папку каждого класса, читает изображения,
    масштабирует до IMG_SIZE×IMG_SIZE и нормализует пиксели в [0, 1].
    Возвращает:
        images — numpy-массив формы (N, 100, 100, 3)
        labels — numpy-массив меток: 0 = bulldozer, 1 = yo-yo
    """
    images = []
    labels = []

    for label_idx, class_name in enumerate(CLASS_NAMES):
        class_path = os.path.join(dataset_path, class_name)
        if not os.path.exists(class_path):
            print(f"Папка не найдена: {class_path}")
            continue

        count = 0
        for filename in os.listdir(class_path):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                img_path = os.path.join(class_path, filename)
                img = imread_unicode(img_path)
                if img is None:
                    continue
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img / 255.0  # нормализация: [0,255] → [0,1]
                images.append(img)
                labels.append(label_idx)
                count += 1

        print(f"  {class_name}: {count} изображений (метка {label_idx})")

    return np.array(images), np.array(labels)


print("Загрузка изображений...")
X, y = load_images(DATASET_PATH)
print(f"Загружено {len(X)} изображений, 2 класса: {CLASS_NAMES}")

if len(X) == 0:
    raise RuntimeError(
        f"Нет данных для обучения. Проверьте папки: {CLASS_NAMES} в {DATASET_PATH}."
    )

# ─── Подготовка данных ──────────────────────────────────────────────────────────
# FFNN не понимает 2D-картинки — «разворачиваем» каждое изображение
# (100×100×3) в плоский вектор из 30 000 чисел
X = X.reshape(len(X), -1)  # форма: (N, 30000)

# stratify=y гарантирует одинаковое соотношение классов в обеих выборках
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# При бинарной классификации метки остаются 0 и 1 — to_categorical не нужен.
# Выходной слой sigmoid выдаёт одно число: P(yo-yo).

# ─── Архитектура FFNN ───────────────────────────────────────────────────────────
# При малом датасете (~168 обучающих изображений) модель намеренно небольшая
# с сильной регуляризацией, чтобы не «зазубрить» данные.
# kernel_regularizer=l2(1e-3) — жёсткий штраф за большие веса
# BatchNormalization — нормализует активации → устойчивее сходится
model = Sequential([
    # 30000 → 256: принимает плоский вектор пикселей
    Dense(256, activation="relu", input_shape=(IMG_SIZE * IMG_SIZE * 3,),
          kernel_regularizer=l2(1e-3)),
    BatchNormalization(),
    Dropout(0.5),  # отключаем 50% нейронов — жёсткая защита от переобучения

    Dense(128, activation="relu", kernel_regularizer=l2(1e-3)),
    BatchNormalization(),
    Dropout(0.4),

    Dense(64, activation="relu", kernel_regularizer=l2(1e-3)),
    Dropout(0.3),

    # Выходной слой для бинарной классификации:
    # sigmoid выдаёт одно число в [0,1] — вероятность класса yo-yo (метка 1)
    Dense(1, activation="sigmoid"),
])

# ─── Компиляция ─────────────────────────────────────────────────────────────────
# binary_crossentropy — правильная функция потерь для 2 классов
model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
              loss="binary_crossentropy",
              metrics=["accuracy"])
model.summary()

# ─── Колбэки ────────────────────────────────────────────────────────────────────
callbacks = [
    # EarlyStopping: если val_loss не улучшается 30 эпох — останавливаем
    # restore_best_weights=True — берём веса из лучшей эпохи, а не последней
    EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True, verbose=1),

    # ReduceLROnPlateau: если val_loss стоит 12 эпох — уменьшаем lr в 2 раза
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=12, min_lr=1e-7, verbose=1),
]

# ─── Обучение ───────────────────────────────────────────────────────────────────
# model.fit: прямой проход → ошибка → обратный проход → обновление весов Adam-ом
history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
)

# ─── Итоговая оценка ────────────────────────────────────────────────────────────
scores = model.evaluate(X_test, y_test, verbose=2)
print(f"Точность на тестовом наборе: {scores[1] * 100:.2f}%")
print(f"Потери на тестовом наборе:   {scores[0]:.4f}")

# ─── Сохранение модели ──────────────────────────────────────────────────────────
os.makedirs(CLASSIFIER_DIR, exist_ok=True)
model_path = os.path.join(CLASSIFIER_DIR, "ffnn_classifier.keras")
model.save(model_path)
print(f"Модель сохранена: {model_path}")

# ─── Визуализация обучения ──────────────────────────────────────────────────────
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="train_accuracy", marker="o")
plt.plot(history.history["val_accuracy"], label="val_accuracy", marker="o")
plt.xlabel("Эпоха")
plt.ylabel("Точность")
plt.title("Точность обучения")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="train_loss", marker="o")
plt.plot(history.history["val_loss"], label="val_loss", marker="o")
plt.xlabel("Эпоха")
plt.ylabel("Потери")
plt.title("Потери обучения")
plt.legend()
plt.grid(True)

plt.tight_layout()

plot_path = os.path.join(_HERE, 'ffnn_training_plot.png')
plt.savefig(plot_path, dpi=150)
print(f"График сохранён: {plot_path}")

plt.show()
