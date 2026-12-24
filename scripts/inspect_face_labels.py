# check
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


LABELS_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset\etcs\face_parsed_labels"
)

# Возьмём три примера
sample_ids = ["00001", "00011", "00016"]

fig, axes = plt.subplots(
    len(sample_ids), 2,
    figsize=(10, 5 * len(sample_ids))
)

for i, image_id in enumerate(sample_ids):

    label_path = LABELS_DIR / f"{image_id}.npy"

    # Загружаем числовой массив
    labels = np.load(label_path, allow_pickle=False)

    print(f"\nФайл: {image_id}.npy")
    print("Размер массива:", labels.shape)
    print("Тип данных:", labels.dtype)

    unique_values, counts = np.unique(
        labels, return_counts=True
    )

    print("Номера классов:", unique_values)
    print("Количество классов:", len(unique_values))

    print("Распределение классов:")
    for value, count in zip(unique_values, counts):
        print(f"  Класс {value}: {count} пикселей")

    # Показываем карту классов
    axes[i, 0].imshow(labels, cmap="tab20")
    axes[i, 0].set_title(f"Карта сегментации {image_id}")

    # Показываем только области с классами 1 и 10
    face_mask = np.isin(labels, [1, 10])

    axes[i, 1].imshow(face_mask, cmap="gray")
    axes[i, 1].set_title("Маска классов 1 и 10")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()
plt.show()