import os
import sys
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
# MobileNetV2 — лёгкая CNN, предобученная на ImageNet (1.4 млн изображений, 1000 классов).
# Она уже умеет распознавать края, текстуры, формы — нам остаётся только дообучить
# верхний классификатор на наших данных (transfer learning).
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
# preprocess_input масштабирует пиксели из [0,255] в [-1,1] — именно этого ожидает MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
# GlobalAveragePooling2D — усредняет карты признаков в один вектор (заменяет Flatten)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# ─── Конфигурация ───────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))

IMG_SIZE = 128          # 128×128 — минимальный рекомендованный размер для MobileNetV2
DATASET_PATH   = os.path.normpath(os.path.join(_HERE, '..', 'dataset'))
CLASSIFIER_DIR = os.path.normpath(os.path.join(_HERE, '..', 'classifier'))
BATCH_SIZE = 16

# Фаза 1: обучаем только «голову» (база заморожена) — быстро, не ломает предобученные веса
EPOCHS_HEAD = 30
# Фаза 2: размораживаем верхние слои базы и дообучаем с очень маленьким lr
EPOCHS_FINETUNE = 50

# Названия папок датасета = названия классов (метка 0 → bulldozer, метка 1 → yo-yo)
CLASS_NAMES = ['bulldozer', 'yo-yo']


def imread_unicode(path):
    """BGR с диска; обход бага cv2.imread на путях с кириллицей."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ─── Загрузка данных ────────────────────────────────────────────────────────────
def load_images(dataset_path):
    """
    Читает изображения из папок классов.
    Возвращает:
        images — массив (N, 128, 128, 3) в формате RGB, float32, пиксели в [0,255]
                 (preprocess_input применяется позже)
        labels — массив меток 0 / 1
    """
    images, labels = [], []

    for label_idx, class_name in enumerate(CLASS_NAMES):
        class_path = os.path.join(dataset_path, class_name)
        if not os.path.exists(class_path):
            print(f"Папка не найдена: {class_path}")
            continue

        count = 0
        for filename in os.listdir(class_path):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                img = imread_unicode(os.path.join(class_path, filename))
                if img is None:
                    continue
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # MobileNetV2 ожидает RGB
                images.append(img.astype('float32'))
                labels.append(label_idx)
                count += 1

        print(f"  {class_name}: {count} изображений (метка {label_idx})")

    return np.array(images), np.array(labels)


print("Загрузка изображений...")
X, y = load_images(DATASET_PATH)
print(f"Загружено {len(X)} изображений, классы: {CLASS_NAMES}")

if len(X) == 0:
    print("Нет изображений. Проверьте DATASET_PATH и папки классов.")
    sys.exit(1)

# ─── Подготовка данных ──────────────────────────────────────────────────────────
# stratify=y — сохраняем соотношение классов одинаковым в train и test
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# preprocess_input масштабирует пиксели из [0,255] → [-1,1]
# Это обязательно для MobileNetV2 — без этого модель работает некорректно
X_train = preprocess_input(X_train_raw.copy())
X_test  = preprocess_input(X_test_raw.copy())

# ─── Transfer learning: архитектура ─────────────────────────────────────────────
# Загружаем MobileNetV2 без финального классификатора (include_top=False).
# weights='imagenet' — веса, обученные на 1.4 млн фотографий.
# base_model.trainable = False — база заморожена, обучаем только нашу «голову».
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False  # заморозить все слои базы на фазу 1

# Добавляем свою «голову» поверх базы
x = base_model.output
# GlobalAveragePooling2D усредняет карту признаков по пространству → компактный вектор
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu', kernel_regularizer=l2(1e-4))(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
# sigmoid: одно число P(yo-yo); P(bulldozer) = 1 − P(yo-yo)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# ─── Аугментация данных ─────────────────────────────────────────────────────────
# При малом датасете аугментация критически важна:
# каждую эпоху изображение случайно трансформируется → сеть видит «разные» данные
train_datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=(0.8, 1.2),
    fill_mode='nearest'
)

# ─── Фаза 1: обучение головы (база заморожена) ──────────────────────────────────
# Большой lr допустим — база заморожена, изменяются только Dense-слои головы.
# Уже после 10–20 эпох голова хорошо настраивается на наши классы.
print("\n── Фаза 1: обучение классификатора (база заморожена) ──")

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

train_gen1 = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)

callbacks_phase1 = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
]

history1 = model.fit(
    train_gen1,
    steps_per_epoch=max(1, len(X_train) // BATCH_SIZE),
    epochs=EPOCHS_HEAD,
    validation_data=(X_test, y_test),
    callbacks=callbacks_phase1
)

# ─── Фаза 2: fine-tuning верхних слоёв базы ─────────────────────────────────────
# Размораживаем верхние 30 слоёв базы — они отвечают за высокоуровневые признаки
# (части объектов, специфичные формы), которые наиболее полезны для наших классов.
# Нижние слои (края, градиенты) оставляем замороженными — они универсальны.
# ОЧЕНЬ маленький lr (1e-5): крупный шаг сломает уже хорошие предобученные веса.
print("\n── Фаза 2: fine-tuning верхних слоёв базы ──")

base_model.trainable = True
for layer in base_model.layers[:-30]:  # заморозить всё кроме последних 30 слоёв
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

train_gen2 = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)

callbacks_phase2 = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-8, verbose=1),
]

history2 = model.fit(
    train_gen2,
    steps_per_epoch=max(1, len(X_train) // BATCH_SIZE),
    epochs=EPOCHS_FINETUNE,
    validation_data=(X_test, y_test),
    callbacks=callbacks_phase2
)

# ─── Итоговая оценка ────────────────────────────────────────────────────────────
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f"\nТочность на тестовых данных: {test_acc * 100:.2f}%")

# ─── Сохранение модели ──────────────────────────────────────────────────────────
os.makedirs(CLASSIFIER_DIR, exist_ok=True)
model_path = os.path.join(CLASSIFIER_DIR, 'mobilenet_classifier.h5')
model.save(model_path)
print(f"Модель сохранена: {model_path}")

# ─── Визуализация обучения (обе фазы на одном графике) ──────────────────────────
# Склеиваем историю фазы 1 и фазы 2 для непрерывного отображения
def merge(h1, h2, key):
    return h1.history[key] + h2.history[key]

n_phase1 = len(history1.history['accuracy'])  # граница между фазами на графике

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(merge(history1, history2, 'accuracy'), label='Точность')
plt.plot(merge(history1, history2, 'val_accuracy'), label='Точность на валидации')
# Серая пунктирная линия показывает, где закончилась фаза 1 и началась фаза 2
plt.axvline(n_phase1, color='gray', linestyle='--', label='Fine-tuning →')
plt.title('График точности (MobileNetV2)')
plt.xlabel('Эпоха')
plt.ylabel('Точность')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(merge(history1, history2, 'loss'), label='Потери')
plt.plot(merge(history1, history2, 'val_loss'), label='Потери на валидации')
plt.axvline(n_phase1, color='gray', linestyle='--', label='Fine-tuning →')
plt.title('График потерь (MobileNetV2)')
plt.xlabel('Эпоха')
plt.ylabel('Потери')
plt.legend()
plt.grid(True)

plt.tight_layout()

plot_path = os.path.join(_HERE, 'mobilenet_training_plot.png')
plt.savefig(plot_path, dpi=150)
print(f"График сохранён: {plot_path}")

plt.show()
