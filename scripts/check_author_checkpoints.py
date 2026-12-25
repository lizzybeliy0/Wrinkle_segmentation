# check
from pathlib import Path
import sys

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from unet.unet_model import UNet


CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "authors_release"


def extract_state_dict(checkpoint):
    """Получает словарь весов из checkpoint."""

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint должен содержать словарь.")

    for key in ("model", "model_state_dict", "state_dict"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key], key

    return checkpoint, "root"


def inspect_checkpoint(filename, n_channels, n_classes):

    path = CHECKPOINT_DIR / filename

    print("\n" + "=" * 65)
    print("Файл:", filename)
    print("=" * 65)

    if not path.is_file():
        raise FileNotFoundError(path)

    print(f"Размер файла: {path.stat().st_size / 1024**2:.2f} MB")

    # Загружаем на CPU, чтобы не занимать видеопамять
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    print("Тип содержимого:", type(checkpoint).__name__)

    if isinstance(checkpoint, dict):
        print("Ключи верхнего уровня:", list(checkpoint.keys())[:15])

    state_dict, source = extract_state_dict(checkpoint)

    # Убираем префикс DataParallel, если он присутствует
    if state_dict and all(
        key.startswith("module.") for key in state_dict
    ):
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

    print("Откуда получены веса:", source)
    print("Количество тензоров:", len(state_dict))

    total_parameters = sum(
        value.numel()
        for value in state_dict.values()
        if isinstance(value, torch.Tensor)
    )

    print(f"Количество параметров: {total_parameters:,}")

    print("\nПервые 5 слоёв:")

    for key, value in list(state_dict.items())[:5]:
        if isinstance(value, torch.Tensor):
            print(key, tuple(value.shape))

    print("\nПоследние 5 слоёв:")

    for key, value in list(state_dict.items())[-5:]:
        if isinstance(value, torch.Tensor):
            print(key, tuple(value.shape))

    # Создаём соответствующую архитектуру
    model = UNet(
        n_channels=n_channels,
        n_classes=n_classes,
        bilinear=True
    )

    # Проверяем полное совпадение всех весов и слоёв
    model.load_state_dict(state_dict, strict=True)

    print("\nПРОВЕРКА АРХИТЕКТУРЫ: УСПЕШНО")
    print(f"Входных каналов: {n_channels}")
    print(f"Выходных каналов: {n_classes}")

    del checkpoint, state_dict, model


def main():

    print("Проверка опубликованных U-Net моделей авторов")
    print("Устройство: CPU (GPU не используется)")

    inspect_checkpoint(
        filename="stage1_unet.pth",
        n_channels=3,
        n_classes=1
    )

    inspect_checkpoint(
        filename="stage2_unet.pth",
        n_channels=4,
        n_classes=2
    )

    print("\n" + "=" * 65)
    print("ОБЕ U-NET МОДЕЛИ ПРОВЕРЕНЫ!")
    print("=" * 65)


if __name__ == "__main__":
    main()