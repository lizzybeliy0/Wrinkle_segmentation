# check
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


BASE = Path(r"F:\diplom\datasets\ffhq-wrinkle-dataset")

FACE_DIR = BASE / "face_images"
MASKED_DIR = BASE / "masked_face_images"
MANUAL_DIR = BASE / "data" / "manual_wrinkle_masks"
WEAK_DIR = BASE / "data" / "weak_wrinkle_masks"

sample_ids = ["00001", "00011", "00016"]

fig, axes = plt.subplots(
    len(sample_ids), 4, figsize=(16, 12)
)

for i, image_id in enumerate(sample_ids):

    folder = f"{(int(image_id) // 1000) * 1000:05d}"

    original = np.array(
        Image.open(FACE_DIR / f"{image_id}.png").convert("RGB")
    )

    masked = np.array(
        Image.open(MASKED_DIR / f"{image_id}.png").convert("RGB")
    )

    weak = np.array(
        Image.open(
            WEAK_DIR / folder / f"{image_id}.png"
        ).convert("L")
    )

    manual = np.array(
        Image.open(MANUAL_DIR / f"{image_id}.png").convert("L")
    )

    print(f"\nИзображение {image_id}")
    print("Original:", original.shape)
    print("Masked:", masked.shape)
    print("Weak texture:", weak.shape)
    print("Manual mask:", manual.shape)
    print("Доля чёрных пикселей вне RGB-маски:",
          np.mean(np.all(masked == 0, axis=2)))

    images = [
        (original, "Исходное фото", None),
        (masked, "Masked face image", None),
        (weak, "Weak texture map", "gray"),
        (manual, "Manual wrinkle mask", "gray"),
    ]

    for j, (image, title, cmap) in enumerate(images):
        axes[i, j].imshow(image, cmap=cmap)
        axes[i, j].set_title(title)
        axes[i, j].axis("off")

    axes[i, 0].set_ylabel(image_id, fontsize=12)

plt.tight_layout()
plt.show()