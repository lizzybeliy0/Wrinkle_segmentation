# ffhq_dataset.py
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_id_list(file_path):
    """Читает ID изображений из текстового файла."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Файл со списком ID не найден: {file_path}")

    ids = [
        line.strip()
        for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not ids:
        raise ValueError(f"Список ID пуст: {file_path}")

    if len(ids) != len(set(ids)):
        raise ValueError(f"В списке есть повторяющиеся ID: {file_path}")

    for image_id in ids:
        if len(image_id) != 5 or not image_id.isdigit():
            raise ValueError(f"Некорректный ID: {image_id}")

    return ids


def get_bucket(image_id):
    """Определяет папку изображения FFHQ по его номеру."""

    number = int(image_id)
    bucket = (number // 1000) * 1000

    return f"{bucket:05d}"


def load_rgb(path, image_size=None):
    """Загружает RGB-фотографию и преобразует её в тензор."""

    with Image.open(path) as image:
        image = image.convert("RGB")

        if image_size is not None:
            image = image.resize(
                (image_size, image_size),
                Image.Resampling.BILINEAR
            )

        array = np.array(image, dtype=np.float32)

    # HWC -> CHW
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()

    # Нормализация в диапазон [-1, 1]
    tensor = tensor / 127.5 - 1.0

    return tensor


def load_grayscale(path, image_size=None):
    """Загружает текстурную карту и преобразует её в тензор."""

    with Image.open(path) as image:
        image = image.convert("L")

        if image_size is not None:
            image = image.resize(
                (image_size, image_size),
                Image.Resampling.BILINEAR
            )

        array = np.array(image, dtype=np.float32)

    # H,W -> 1,H,W
    tensor = torch.from_numpy(array).unsqueeze(0)

    tensor = tensor / 127.5 - 1.0

    return tensor


def load_manual_mask(path, image_size=None):
    """Загружает бинарную ручную маску морщин."""

    with Image.open(path) as image:
        image = image.convert("L")

        if image_size is not None:
            image = image.resize(
                (image_size, image_size),
                Image.Resampling.NEAREST
            )

        array = np.array(image, dtype=np.uint8)

    # Фон = 0, морщины = 1
    binary_mask = (array > 127).astype(np.int64)

    return torch.from_numpy(binary_mask)


class WeakWrinkleDataset(Dataset):
    """
    Dataset для первого этапа — Pretraining.

    Вход:
        RGB-фотография (3 канала).

    Цель:
        Слабая текстурная карта (1 канал).
    """

    def __init__(
        self,
        images_dir,
        weak_masks_dir,
        split_file,
        image_size=None
    ):

        self.images_dir = Path(images_dir)
        self.weak_masks_dir = Path(weak_masks_dir)
        self.ids = read_id_list(split_file)
        self.image_size = image_size

        self.samples = []

        for image_id in self.ids:

            bucket = get_bucket(image_id)
            filename = f"{image_id}.png"

            image_path = (
                self.images_dir / bucket / filename
            )

            texture_path = (
                self.weak_masks_dir / bucket / filename
            )

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            if not texture_path.is_file():
                raise FileNotFoundError(texture_path)

            self.samples.append(
                (image_path, texture_path, image_id)
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, texture_path, image_id = self.samples[index]

        image = load_rgb(image_path, self.image_size)

        texture = load_grayscale(
            texture_path,
            self.image_size
        )

        if image.shape[1:] != texture.shape[1:]:
            raise ValueError(
                f"Размеры изображения и карты не совпадают: {image_id}"
            )

        return image, texture, image_id


class ManualWrinkleDataset(Dataset):
    """
    Dataset для второго этапа — Fine-tuning.

    Вход:
        Masked RGB (3 канала) + Texture Map (1 канал).

    Цель:
        Бинарная ручная маска морщин.
    """

    def __init__(
        self,
        masked_images_dir,
        weak_masks_dir,
        manual_masks_dir,
        split_file,
        image_size=None
    ):

        self.masked_images_dir = Path(masked_images_dir)
        self.weak_masks_dir = Path(weak_masks_dir)
        self.manual_masks_dir = Path(manual_masks_dir)

        self.ids = read_id_list(split_file)
        self.image_size = image_size

        self.samples = []

        for image_id in self.ids:

            bucket = get_bucket(image_id)
            filename = f"{image_id}.png"

            image_path = (
                self.masked_images_dir / filename
            )

            texture_path = (
                self.weak_masks_dir / bucket / filename
            )

            mask_path = (
                self.manual_masks_dir / filename
            )

            for path in (image_path, texture_path, mask_path):
                if not path.is_file():
                    raise FileNotFoundError(path)

            self.samples.append(
                (image_path, texture_path, mask_path, image_id)
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, texture_path, mask_path, image_id = (
            self.samples[index]
        )

        # Маскированное RGB-изображение
        image = load_rgb(image_path, self.image_size)

        # Слабая текстурная карта
        texture = load_grayscale(
            texture_path,
            self.image_size
        )

        # Ручная бинарная маска морщин
        mask = load_manual_mask(
            mask_path,
            self.image_size
        )

        if image.shape[1:] != texture.shape[1:]:
            raise ValueError(
                f"Размеры RGB и Texture не совпадают: {image_id}"
            )

        if image.shape[1:] != mask.shape:
            raise ValueError(
                f"Размеры RGB и ручной маски не совпадают: {image_id}"
            )

        # Объединяем RGB и текстурную карту:
        # 3 + 1 = 4 входных канала
        combined = torch.cat(
            [image, texture],
            dim=0
        )

        return combined, mask, image_id