import os
import sys
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
# Conv2D           — сверточный слой: выделяет локальные признаки (края, текстуры)
# MaxPooling2D     — пулинг: уменьшает пространственный размер, сохраняя важные признаки
# Flatten          — разворачивает карты признаков в плоский вектор
# Dense            — полносвязный слой
# Dropout          — регуляризация: случайно отключает нейроны при обучении
# BatchNormalization — нормализует активации внутри батча → стабильнее и быстрее сходится
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# ─── Конфигурация ───────────────────────────────────────────────────────────────
# _HERE — папка, где лежит этот скрипт (lab3/)
# Датасет и папка classifier находятся рядом с lab3/ в корне проекта
_HERE = os.path.dirname(os.path.abspath(__file__))

IMG_SIZE = 100          # все изображения приводятся к квадрату 100×100 пикселей
DATASET_PATH   = os.path.normpath(os.path.join(_HERE, '..', 'dataset'))    # ../dataset/
CLASSIFIER_DIR = os.path.normpath(os.path.join(_HERE, '..', 'classifier')) # ../classifier/
BATCH_SIZE = 16         # маленький батч → больше шагов градиента за эпоху (важно для малого датасета)
EPOCHS = 150            # максимум эпох; EarlyStopping остановит раньше, если нужно
LEARNING_RATE = 1e-4    # пониженный lr → более аккуратное обновление весов

# Названия папок датасета = названия классов (2 класса → бинарная классификация)
CLASS_NAMES = ['bulldozer', 'yo-yo']  # метка 0 → bulldozer, метка 1 → yo-yo


def imread_unicode(path):
    """
    Читает изображение с диска в формате BGR.
    Стандартный cv2.imread() на Windows не работает с путями, содержащими
    кириллицу. Обходим: читаем файл как сырые байты (numpy), потом декодируем.
    """
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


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
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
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
    print("Не загружено ни одного изображения. Проверьте DATASET_PATH и папки классов.")
    sys.exit(1)

# ─── Подготовка данных ──────────────────────────────────────────────────────────
# Делим датасет: 80% — обучение, 20% — тест
# stratify=y гарантирует одинаковое соотношение классов в обеих выборках
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# При бинарной классификации метки остаются как 0 и 1 — to_categorical не нужен.
# Выходной слой sigmoid выдаёт одно число: P(класс=1), т.е. P(yo-yo).
# P(bulldozer) = 1 - P(yo-yo)

# ─── Архитектура CNN ────────────────────────────────────────────────────────────
# 3 свёрточных блока — оптимально для ~168 обучающих изображений.
# 4-й блок при таком датасете только усиливал бы переобучение.
# padding='same' сохраняет пространственный размер карты после свёртки.
# BatchNormalization нормализует активации → устойчивее обучение.
# kernel_regularizer=l2 штрафует за слишком большие веса → снижает переобучение.
model = Sequential([
    # ── Блок 1: 32 фильтра, 100×100 → 50×50 ──
    Conv2D(32, (3, 3), activation='relu', padding='same',
           input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    # ── Блок 2: 64 фильтра, 50×50 → 25×25 ──
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    # ── Блок 3: 128 фильтров, 25×25 → 12×12 ──
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    # Разворачиваем 3D-карты признаков в плоский вектор
    Flatten(),

    # Полносвязный слой с L2-регуляризацией
    Dense(128, activation='relu', kernel_regularizer=l2(1e-4)),
    Dropout(0.5),  # отключаем 50% нейронов — защита от переобучения

    Dense(64, activation='relu', kernel_regularizer=l2(1e-4)),
    Dropout(0.3),

    # Выходной слой для бинарной классификации:
    # sigmoid выдаёт одно число в [0,1] — вероятность класса yo-yo (метка 1)
    Dense(1, activation='sigmoid')
])

# ─── Компиляция ─────────────────────────────────────────────────────────────────
# binary_crossentropy — правильная функция потерь для задачи с 2 классами
# точнее categorical_crossentropy при бинарной классификации
model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# ─── Аугментация данных ─────────────────────────────────────────────────────────
# Критически важно при малом датасете (~168 обучающих изображений):
# каждую эпоху изображение случайно трансформируется → сеть видит «разные» данные
train_datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.25,
    height_shift_range=0.25,
    shear_range=0.2,
    zoom_range=0.25,
    horizontal_flip=True,
    brightness_range=(0.8, 1.2),
    fill_mode='nearest'
)

train_generator = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)

# ─── Колбэки ────────────────────────────────────────────────────────────────────
callbacks = [
    # EarlyStopping: если val_loss не улучшается 25 эпох — останавливаем
    # restore_best_weights=True — возвращаем веса лучшей эпохи, а не последней
    EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True, verbose=1),

    # ReduceLROnPlateau: если val_loss не улучшается 10 эпох — уменьшаем lr в 2 раза
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7, verbose=1),
]

# ─── Обучение ───────────────────────────────────────────────────────────────────
history = model.fit(
    train_generator,
    steps_per_epoch=max(1, len(X_train) // BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=(X_test, y_test),
    callbacks=callbacks
)

# ─── Итоговая оценка ────────────────────────────────────────────────────────────
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f"\nТочность на тестовых данных: {test_acc * 100:.2f}%")

# ─── Сохранение модели ──────────────────────────────────────────────────────────
os.makedirs(CLASSIFIER_DIR, exist_ok=True)
model_path = os.path.join(CLASSIFIER_DIR, 'cnn_classifier.h5')
model.save(model_path)
print(f"Модель сохранена: {model_path}")

# ─── Визуализация обучения ──────────────────────────────────────────────────────
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Точность')
plt.plot(history.history['val_accuracy'], label='Точность на валидации')
plt.title('График точности')
plt.xlabel('Эпоха')
plt.ylabel('Точность')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Потери')
plt.plot(history.history['val_loss'], label='Потери на валидации')
plt.title('График потерь')
plt.xlabel('Эпоха')
plt.ylabel('Потери')
plt.legend()
plt.grid(True)

plt.tight_layout()

plot_path = os.path.join(_HERE, 'cnn_training_plot.png')
plt.savefig(plot_path, dpi=150)
print(f"График сохранён: {plot_path}")

plt.show()
