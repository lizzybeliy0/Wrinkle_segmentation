# test_dataloaders.py just test
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader


# Корень проекта добавляем в путь Python
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from datasets.ffhq_dataset import (
    WeakWrinkleDataset,
    ManualWrinkleDataset
)


# Путь к датасету
DATA_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset"
)

SPLITS_DIR = PROJECT_DIR / "splits"


def main():

    print("Создаём Dataset...")

    # Первый этап
    weak_dataset = WeakWrinkleDataset(
        images_dir=r"F:\diplom\datasets\ffhq-dataset\images1024x1024",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        split_file=SPLITS_DIR / "weak_train.txt",
        image_size=None
    )

    # Второй этап
    manual_dataset = ManualWrinkleDataset(
        masked_images_dir=DATA_DIR / "masked_face_images",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        manual_masks_dir=DATA_DIR / "data" / "manual_wrinkle_masks",
        split_file=SPLITS_DIR / "manual_train.txt",
        image_size=None
    )

    print("Weak dataset:", len(weak_dataset))
    print("Manual dataset:", len(manual_dataset))

    # Для проверки берём по одному примеру
    weak_loader = DataLoader(
        weak_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    manual_loader = DataLoader(
        manual_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    weak_image, weak_texture, weak_id = next(iter(weak_loader))

    manual_input, manual_mask, manual_id = next(iter(manual_loader))

    print("\n--- PRETRAINING ---")
    print("ID:", weak_id[0])
    print("RGB shape:", weak_image.shape)
    print("Texture shape:", weak_texture.shape)
    print("RGB range:", weak_image.min().item(), weak_image.max().item())
    print("Texture range:", weak_texture.min().item(), weak_texture.max().item())

    print("\n--- FINE-TUNING ---")
    print("ID:", manual_id[0])
    print("Input shape:", manual_input.shape)
    print("Mask shape:", manual_mask.shape)
    print("Input range:", manual_input.min().item(), manual_input.max().item())
    print("Mask classes:", torch.unique(manual_mask).tolist())

    # Проверки ожидаемых размеров
    assert weak_image.shape == (1, 3, 1024, 1024)
    assert weak_texture.shape == (1, 1, 1024, 1024)

    assert manual_input.shape == (1, 4, 1024, 1024)
    assert manual_mask.shape == (1, 1024, 1024)

    assert set(torch.unique(manual_mask).tolist()).issubset({0, 1})

    print("\nВсе проверки загрузчиков пройдены!")

    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()