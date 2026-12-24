import torch
import torch.nn.functional as F


def pretraining_mse_loss(
    prediction: torch.Tensor,
    target: torch.Tensor
) -> torch.Tensor:
    """
    MSE Loss для первого этапа.

    Сравнивает предсказанную Texture Map
    с исходной слабой текстурной картой.
    """

    if prediction.shape != target.shape:
        raise ValueError(
            f"Размеры не совпадают: "
            f"{prediction.shape} != {target.shape}"
        )

    return F.mse_loss(
        prediction.float(),
        target.float()
    )


def soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Soft Dice Loss для второго этапа.

    logits:
        Предсказание U-Net, форма [B, 2, H, W].

    target:
        Ручная маска морщин, форма [B, H, W].

    eps:
        Малое число для численной стабильности.
    """

    if logits.ndim != 4:
        raise ValueError(
            "Ожидается logits формы [B, C, H, W]"
        )

    if target.ndim != 3:
        raise ValueError(
            "Ожидается target формы [B, H, W]"
        )

    num_classes = logits.shape[1]

    if num_classes != 2:
        raise ValueError(
            f"Ожидалось 2 выходных класса, получено {num_classes}"
        )

    if logits.shape[0] != target.shape[0]:
        raise ValueError("Размеры batch не совпадают")

    if logits.shape[2:] != target.shape[1:]:
        raise ValueError("Пространственные размеры не совпадают")

    # Вероятности двух классов
    probabilities = torch.softmax(
        logits.float(),
        dim=1
    )

    # Преобразуем ручную маску в one-hot:
    # класс 0 — фон
    # класс 1 — морщина
    target_one_hot = F.one_hot(
        target.long(),
        num_classes=num_classes
    )

    target_one_hot = target_one_hot.permute(
        0, 3, 1, 2
    ).float()

    # Считаем пересечение предсказания и разметки
    intersection = (
        probabilities * target_one_hot
    ).sum(dim=(0, 2, 3))

    # Считаем сумму площадей
    denominator = (
        probabilities.sum(dim=(0, 2, 3)) +
        target_one_hot.sum(dim=(0, 2, 3))
    )

    dice = (
        2.0 * intersection + eps
    ) / (
        denominator + eps
    )

    # Усреднение по двум классам
    loss = 1.0 - dice.mean()

    return loss