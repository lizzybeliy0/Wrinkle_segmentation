# test_unet_fp32_step.py just check full step of study CNN on my GTX
from pathlib import Path
import sys
import gc

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from unet.unet_model import UNet

from datasets.ffhq_dataset import (
    WeakWrinkleDataset,
    ManualWrinkleDataset
)

from utils.losses import (
    pretraining_mse_loss,
    soft_dice_loss
)


DATA_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset"
)

SPLITS_DIR = PROJECT_DIR / "splits"

DEVICE = torch.device("cuda")


def run_training_step(
    stage_name,
    input_tensor,
    target_tensor,
    in_channels,
    out_channels,
    learning_rate,
    loss_function
):

    print("\n" + "=" * 55)
    print(stage_name)
    print("=" * 55)

    model = None
    optimizer = None
    x = None
    target = None
    prediction = None
    loss = None
    before = None

    try:
        # Создаём оригинальную архитектуру U-Net
        model = UNet(
            n_channels=in_channels,
            n_classes=out_channels,
            bilinear=True
        ).to(DEVICE)

        model.train()

        # Используем параметры AdamW из статьи
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.05
        )

        # Переносим данные на GPU
        x = input_tensor.unsqueeze(0).to(DEVICE)
        target = target_tensor.unsqueeze(0).to(DEVICE)

        # Запоминаем вес, чтобы проверить его изменение
        before = next(model.parameters()).detach().clone()

        optimizer.zero_grad(set_to_none=True)

        torch.cuda.reset_peak_memory_stats()

        # FP32: никаких autocast и GradScaler
        prediction = model(x)

        # Считаем функцию потерь
        loss = loss_function(prediction, target)

        if not torch.isfinite(loss).item():
            raise RuntimeError("Loss содержит NaN или Inf!")

        print("Input:", tuple(x.shape))
        print("Prediction:", tuple(prediction.shape))
        print("Loss:", loss.item())

        # Обратное распространение ошибки
        loss.backward()

        # Проверяем градиенты
        total_gradients = 0
        finite_gradients = 0

        for parameter in model.parameters():

            if parameter.grad is not None:
                total_gradients += 1

                if torch.isfinite(parameter.grad).all().item():
                    finite_gradients += 1

        print(
            "Конечные градиенты:",
            finite_gradients,
            "/",
            total_gradients
        )

        if total_gradients == 0:
            raise RuntimeError("Градиенты не рассчитаны!")

        if finite_gradients != total_gradients:
            raise RuntimeError("Обнаружены NaN или Inf в градиентах!")

        # Обновляем параметры модели
        optimizer.step()

        torch.cuda.synchronize()

        # Проверяем, изменились ли веса
        after = next(model.parameters()).detach()

        weights_changed = not torch.equal(before, after)

        print("Веса модели изменились:", weights_changed)

        if not weights_changed:
            raise RuntimeError("Оптимизатор не изменил веса!")

        # Измеряем максимальный расход видеопамяти
        peak_memory = (
            torch.cuda.max_memory_allocated() / 1024**3
        )

        print(f"Пиковая видеопамять: {peak_memory:.2f} GB")

        print("\nШаг обучения успешно выполнен!")

        return True

    except torch.cuda.OutOfMemoryError:
        print("\nОШИБКА: недостаточно видеопамяти!")
        return False

    except Exception as error:
        print("\nОШИБКА:", repr(error))
        return False

    finally:
        model = None
        optimizer = None
        x = None
        target = None
        prediction = None
        loss = None
        before = None

        gc.collect()
        torch.cuda.empty_cache()


def main():

    print("GPU:", torch.cuda.get_device_name(0))

    # ==========================================
    # Этап 1: PRETRAINING
    # ==========================================

    print("\nЗагружаем слабые данные...")

    weak_dataset = WeakWrinkleDataset(
        images_dir=r"F:\diplom\datasets\ffhq-dataset\images1024x1024",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        split_file=SPLITS_DIR / "weak_train.txt",
        image_size=None
    )

    weak_image, weak_texture, weak_id = weak_dataset[0]

    print("ID:", weak_id)

    pretraining_ok = run_training_step(
        stage_name="PRETRAINING — FP32",
        input_tensor=weak_image,
        target_tensor=weak_texture,
        in_channels=3,
        out_channels=1,
        learning_rate=0.001,
        loss_function=pretraining_mse_loss
    )

    del weak_dataset, weak_image, weak_texture
    gc.collect()
    torch.cuda.empty_cache()

    # ==========================================
    # Этап 2: FINE-TUNING
    # ==========================================

    print("\nЗагружаем ручные данные...")

    manual_dataset = ManualWrinkleDataset(
        masked_images_dir=DATA_DIR / "masked_face_images",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        manual_masks_dir=DATA_DIR / "data" / "manual_wrinkle_masks",
        split_file=SPLITS_DIR / "manual_train.txt",
        image_size=None
    )

    manual_input, manual_mask, manual_id = manual_dataset[0]

    print("ID:", manual_id)

    finetuning_ok = run_training_step(
        stage_name="FINE-TUNING — FP32",
        input_tensor=manual_input,
        target_tensor=manual_mask,
        in_channels=4,
        out_channels=2,
        learning_rate=0.0001,
        loss_function=soft_dice_loss
    )

    print("\n" + "=" * 55)
    print("ИТОГ")
    print("=" * 55)

    print(
        "Pretraining:",
        "УСПЕХ" if pretraining_ok else "НЕ ПРОШЁЛ"
    )

    print(
        "Fine-tuning:",
        "УСПЕХ" if finetuning_ok else "НЕ ПРОШЁЛ"
    )

    if pretraining_ok and finetuning_ok:
        print("\nОба этапа успешно прошли проверку FP32!")

    print("\nПолноценное обучение ещё не запускалось.")


if __name__ == "__main__":
    main()