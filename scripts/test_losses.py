# test_losses.py just test that i can study my CNN on my GTX 1660 Ti
from pathlib import Path
import sys

# Получаем путь к корневой папке проекта CNN1
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Добавляем корень проекта в пути поиска Python
sys.path.insert(0, str(PROJECT_DIR))

# Теперь Python сможет найти пакет utils
from utils.losses import (
    pretraining_mse_loss,
    soft_dice_loss
)

import torch


def main():

    print("Проверяем функции потерь...\n")

    # ---------------------------------
    # 1. Проверяем MSE Loss
    # ---------------------------------

    prediction = torch.randn(
        1, 1, 64, 64
    )

    texture = torch.randn(
        1, 1, 64, 64
    )

    mse = pretraining_mse_loss(
        prediction,
        texture
    )

    print("MSE Loss:", mse.item())

    # ---------------------------------
    # 2. Проверяем Soft Dice Loss
    # ---------------------------------

    logits = torch.randn(
        1, 2, 64, 64
    )

    manual_mask = torch.randint(
        0, 2,
        (1, 64, 64)
    )

    dice = soft_dice_loss(
        logits,
        manual_mask
    )

    print("Soft Dice Loss:", dice.item())

    # Проверяем, что Loss конечный
    assert torch.isfinite(mse).item()
    assert torch.isfinite(dice).item()

    print("\nОбе функции потерь работают!")


if __name__ == "__main__":
    main()