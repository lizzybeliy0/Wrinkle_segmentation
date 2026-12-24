# check
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# Пути к данным
IMAGES_DIR = Path(
    r"F:\diplom\datasets\ffhq-dataset\images1024x1024"
)

WEAK_MASKS_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset\data\weak_wrinkle_masks"
)


# Проверяем количество файлов
all_masks = list(WEAK_MASKS_DIR.rglob("*.png"))

print("Количество слабых масок:", len(all_masks))


# Выбираем несколько примеров из разных папок
sample_ids = [
    "00000",
    "00001",
    "00002",
    "01000",
    "01001",
    "49000",
]

fig, axes = plt.subplots(
    len(sample_ids), 3,
    figsize=(12, 4 * len(sample_ids))
)

for i, image_id in enumerate(sample_ids):

    folder_name = f"{(int(image_id) // 1000) * 1000:05d}"

    image_path = IMAGES_DIR / folder_name / f"{image_id}.png"
    mask_path = WEAK_MASKS_DIR / folder_name / f"{image_id}.png"

    if not image_path.exists():
        print(f"Фотография не найдена: {image_path}")
        continue

    if not mask_path.exists():
        print(f"Слабая маска не найдена: {mask_path}")
        continue

    # Загружаем фотографию
    image = Image.open(image_path).convert("RGB")
    image_array = np.array(image)

    # Загружаем слабую маску
    mask_original = Image.open(mask_path)
    mask_array = np.array(mask_original)

    # Приводим изображение маски к grayscale только для анализа и отображения
    mask_gray = np.array(mask_original.convert("L"))

    print(f"\nИзображение: {image_id}")
    print("Размер фотографии:", image.size)
    print("Размер слабой маски:", mask_original.size)
    print("Формат слабой маски:", mask_original.mode)
    print("Минимальное значение:", mask_gray.min())
    print("Максимальное значение:", mask_gray.max())
    print("Количество уникальных значений:", len(np.unique(mask_gray)))
    print("Первые уникальные значения:", np.unique(mask_gray)[:20])

    # Отображаем фотографию
    axes[i, 0].imshow(image_array)
    axes[i, 0].set_title(f"Фото {image_id}")

    # Отображаем слабую маску
    axes[i, 1].imshow(mask_gray, cmap="gray")
    axes[i, 1].set_title("Слабая маска")

    # Отображаем карту в цветовой палитре
    axes[i, 2].imshow(mask_gray, cmap="inferno")
    axes[i, 2].set_title("Слабая маска (цветовая карта)")

    for j in range(3):
        axes[i, j].axis("off")

plt.tight_layout()
plt.show()