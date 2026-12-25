# transfer_learning.py  (n_channels can be 3 4 and 5)
from pathlib import Path

import torch

from unet.unet_model import UNet


def load_pretrained_unet(
    checkpoint_path,
    n_channels=4,
    n_classes=2
):
    """
    Создаёт U-Net для сегментации морщин
    с использованием весов Stage 1.

    Поддерживает 3, 4 и 5 входных каналов.
    """

    if n_channels not in (3, 4, 5):
        raise ValueError(
            "Количество входных каналов должно быть 3, 4 или 5."
        )

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    # Загружаем авторский checkpoint на CPU
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    # Извлекаем веса и удаляем префикс module.
    pretrained_state = {
        key.removeprefix("module."): value
        for key, value in checkpoint["model"].items()
    }

    # Проверяем исходную архитектуру Stage 1
    source_model = UNet(
        n_channels=3,
        n_classes=1,
        bilinear=True
    )

    source_model.load_state_dict(
        pretrained_state,
        strict=True
    )

    # Создаём новую модель для сегментации
    model = UNet(
        n_channels=n_channels,
        n_classes=n_classes,
        bilinear=True
    )

    new_state = model.state_dict()

    first_layer = "inc.double_conv.0.weight"

    output_layers = {
        "outc.conv.weight",
        "outc.conv.bias"
    }

    report = {
        "copied": [],
        "adapted": [],
        "reinitialized": []
    }

    for key in new_state:

        # Последний слой оставляем новым
        if key in output_layers:

            report["reinitialized"].append(key)
            continue

        if key not in pretrained_state:
            raise KeyError(
                f"В Stage 1 отсутствует параметр: {key}"
            )

        # Адаптируем первый свёрточный слой
        if key == first_layer and n_channels != 3:

            old_weights = pretrained_state[key]

            new_weights = torch.zeros_like(
                new_state[key]
            )

            # Копируем веса RGB
            new_weights[:, :3, :, :] = old_weights

            # Дополнительные каналы остаются нулевыми
            new_state[key] = new_weights

            report["adapted"].append(key)

        # Копируем остальные совместимые параметры
        elif new_state[key].shape == pretrained_state[key].shape:

            new_state[key] = pretrained_state[key].clone()

            report["copied"].append(key)

        else:

            raise RuntimeError(
                f"Несовместимый размер параметра: {key}"
            )

    # Загружаем итоговые веса
    model.load_state_dict(
        new_state,
        strict=True
    )

    return model, report
