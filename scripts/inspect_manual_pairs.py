# check
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# Пути к датасетам
IMAGES_DIR = Path(
    r"F:\diplom\datasets\ffhq-dataset\images1024x1024"
)

MASKS_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset\data\manual_wrinkle_masks"
)


# Берём первые 6 ручных масок
mask_paths = sorted(MASKS_DIR.glob("*.png"))[:6]

if not mask_paths:
    raise FileNotFoundError("Ручные маски не найдены!")


fig, axes = plt.subplots(
    len(mask_paths), 3,
    figsize=(12, 4 * len(mask_paths))
)

for i, mask_path in enumerate(mask_paths):

    # Получаем номер изображения из имени маски
    image_id = mask_path.stem

    # Определяем папку с фотографией
    folder_name = f"{(int(image_id) // 1000) * 1000:05d}"

    image_path = IMAGES_DIR / folder_name / f"{image_id}.png"

    if not image_path.exists():
        print(f"Фотография не найдена: {image_path}")
        continue

    # Загружаем фотографию
    image = Image.open(image_path).convert("RGB")
    image_array = np.array(image)

    # Загружаем маску
    mask_original = Image.open(mask_path)
    mask = mask_original.convert("L")
    mask_array = np.array(mask)

    # Информация о данных
    unique_values = np.unique(mask_array)

    print(f"\nИзображение: {image_id}")
    print(f"Размер фотографии: {image.size}")
    print(f"Размер маски: {mask.size}")
    print(f"Исходный формат маски: {mask_original.mode}")
    print(f"Уникальные значения маски: {unique_values[:20]}")
    print(f"Количество уникальных значений: {len(unique_values)}")
    print(f"Доля пикселей маски > 127: "
          f"{np.mean(mask_array > 127):.4f}")

    # Накладываем белые области маски на фотографию красным цветом
    overlay = image_array.copy()
    foreground = mask_array > 127

    overlay[foreground] = (
        0.5 * overlay[foreground] +
        0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    # Показываем три варианта
    axes[i, 0].imshow(image_array)
    axes[i, 0].set_title(f"Фото {image_id}")

    axes[i, 1].imshow(mask_array, cmap="gray", vmin=0, vmax=255)
    axes[i, 1].set_title("Ручная маска")

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Наложение (белая маска)")

    for j in range(3):
        axes[i, j].axis("off")


plt.tight_layout()
plt.show()