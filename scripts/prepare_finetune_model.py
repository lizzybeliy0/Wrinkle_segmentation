# prepare_finetune_model.py
from pathlib import Path
import sys

import torch


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from utils.transfer_learning import load_pretrained_unet


CHECKPOINT = (
    PROJECT_DIR
    / "checkpoints"
    / "authors_release"
    / "stage1_unet.pth"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "checkpoints"
    / "finetuning_initialization"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42


def main():

    torch.manual_seed(SEED)

    print("=" * 60)
    print("ПОДГОТОВКА МОДЕЛИ ДЛЯ FINE-TUNING")
    print("=" * 60)

    print("Устройство:", DEVICE)
    print("Исходный checkpoint:", CHECKPOINT)

    # Создаём четырёхканальную модель
    model, report = load_pretrained_unet(
        checkpoint_path=CHECKPOINT,
        n_channels=4,
        n_classes=2
    )

    print("\nРЕЗУЛЬТАТЫ ПЕРЕНОСА ВЕСОВ")

    print(
        "Скопировано тензоров:",
        len(report["copied"])
    )

    print(
        "Адаптировано тензоров:",
        len(report["adapted"])
    )

    print(
        "Заново инициализировано:",
        len(report["reinitialized"])
    )

    print("\nАдаптированные слои:")

    for name in report["adapted"]:
        print(" ", name)

    print("\nНовые слои:")

    for name in report["reinitialized"]:
        print(" ", name)

    # Загружаем исходные веса для сравнения
    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    original_state = {
        key.removeprefix("module."): value
        for key, value in checkpoint["model"].items()
    }

    new_state = model.state_dict()

    first_layer = "inc.double_conv.0.weight"

    old_weights = original_state[first_layer]
    new_weights = new_state[first_layer]

    print("\nПРОВЕРКА ПЕРВОГО СЛОЯ")

    print(
        "Исходный размер:",
        tuple(old_weights.shape)
    )

    print(
        "Новый размер:",
        tuple(new_weights.shape)
    )

    # Проверяем точное совпадение весов RGB
    rgb_equal = torch.equal(
        old_weights,
        new_weights[:, :3, :, :]
    )

    # Проверяем инициализацию Texture-канала
    texture_zero = bool(
        torch.all(new_weights[:, 3:, :, :] == 0).item()
    )

    # Проверяем все перенесённые тензоры
    copied_equal = all(
        torch.equal(
            original_state[key],
            new_state[key]
        )
        for key in report["copied"]
    )

    print("Веса RGB совпадают:", rgb_equal)
    print("Веса Texture равны нулю:", texture_zero)
    print("Остальные перенесённые веса совпадают:", copied_equal)

    assert rgb_equal, "Ошибка переноса RGB-весов"
    assert texture_zero, "Ошибка инициализации Texture"
    assert copied_equal, "Ошибка переноса остальных весов"

    print("\nПРОВЕРКА ВЫХОДНОГО СЛОЯ")

    print(
        "Размер выходного слоя:",
        tuple(new_state["outc.conv.weight"].shape)
    )

    assert new_state["outc.conv.weight"].shape[0] == 2

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nКоличество параметров:", total_parameters)

    print(
        "Обучаемых параметров:",
        trainable_parameters
    )

    assert total_parameters == trainable_parameters

    # Проверяем прямой проход через модель
    model = model.to(DEVICE)
    model.eval()

    test_input = torch.randn(
        1, 4, 1024, 1024,
        device=DEVICE
    )

    with torch.inference_mode():

        prediction = model(test_input)

    print("\nПРОВЕРКА ПРЯМОГО ПРОХОДА")

    print("Вход:", tuple(test_input.shape))
    print("Выход:", tuple(prediction.shape))

    finite = bool(
        torch.isfinite(prediction).all().item()
    )

    print("Все значения конечны:", finite)

    assert prediction.shape == (1, 2, 1024, 1024)
    assert finite, "Модель выдаёт NaN или Inf"

    # Сохраняем подготовленную модель
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = OUTPUT_DIR / "unet_4ch_from_stage1.pth"

    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "n_channels": 4,
            "n_classes": 2,
            "bilinear": True,
            "seed": SEED,
            "source_checkpoint": str(CHECKPOINT),
            "initialization": "stage1_transfer_zero_extra_channels"
        },
        output_path
    )

    print("\n" + "=" * 60)
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ!")
    print("=" * 60)

    print("Модель сохранена:", output_path)

    print(
        "\nFine-tuning пока не запускался."
    )


if __name__ == "__main__":
    main()
