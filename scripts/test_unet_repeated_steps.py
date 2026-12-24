# test_unet_repeated_steps.py just check full 3 step of study CNN on my GTX
from pathlib import Path
import sys
import gc
import time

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


def run_case(name, dataset, in_channels, out_channels,
             learning_rate, loss_function):

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    model = None
    optimizer = None

    try:
        # Берём один пример
        x, target, image_id = dataset[0]

        x = x.unsqueeze(0).to(DEVICE)
        target = target.unsqueeze(0).to(DEVICE)

        # Создаём модель
        model = UNet(
            n_channels=in_channels,
            n_classes=out_channels,
            bilinear=True
        ).to(DEVICE)

        model.train()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.05,
            foreach=False
        )

        torch.cuda.reset_peak_memory_stats()

        print("ID:", image_id)
        print("Input:", tuple(x.shape))

        for step in range(1, 4):

            start = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)

            # Forward
            prediction = model(x)

            # Loss
            loss = loss_function(prediction, target)

            if not torch.isfinite(loss).item():
                raise RuntimeError("Loss содержит NaN или Inf!")

            # Backward
            loss.backward()

            # Проверка градиентов
            for parameter in model.parameters():
                if parameter.grad is not None:
                    if not torch.isfinite(parameter.grad).all().item():
                        raise RuntimeError("Обнаружены некорректные градиенты!")

            # Обновление весов
            optimizer.step()

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            print(
                f"Шаг {step}/3 | "
                f"Loss: {loss.item():.6f} | "
                f"Время: {elapsed:.2f} сек."
            )

        allocated = torch.cuda.max_memory_allocated() / 1024**3
        reserved = torch.cuda.max_memory_reserved() / 1024**3

        print(f"\nПиковая память allocated: {allocated:.2f} GB")
        print(f"Пиковая память reserved: {reserved:.2f} GB")

        print("\nТри шага успешно выполнены!")

        print("Пауза 10 секунд: посмотри на использование памяти GPU.")

        time.sleep(10)

        return True

    except torch.cuda.OutOfMemoryError:
        print("\nНедостаточно видеопамяти!")
        return False

    except Exception as error:
        print("\nОшибка:", repr(error))
        return False

    finally:
        model = None
        optimizer = None
        x = None
        target = None
        gc.collect()
        torch.cuda.empty_cache()


def main():

    print("GPU:", torch.cuda.get_device_name(0))

    weak_dataset = WeakWrinkleDataset(
        images_dir=r"F:\diplom\datasets\ffhq-dataset\images1024x1024",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        split_file=SPLITS_DIR / "weak_train.txt",
        image_size=None
    )

    pretraining_ok = run_case(
        "PRETRAINING — FP32",
        weak_dataset,
        3,
        1,
        0.001,
        pretraining_mse_loss
    )

    del weak_dataset
    gc.collect()
    torch.cuda.empty_cache()

    manual_dataset = ManualWrinkleDataset(
        masked_images_dir=DATA_DIR / "masked_face_images",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        manual_masks_dir=DATA_DIR / "data" / "manual_wrinkle_masks",
        split_file=SPLITS_DIR / "manual_train.txt",
        image_size=None
    )

    finetuning_ok = run_case(
        "FINE-TUNING — FP32",
        manual_dataset,
        4,
        2,
        0.0001,
        soft_dice_loss
    )

    print("\nИТОГ:")
    print("Pretraining:", pretraining_ok)
    print("Fine-tuning:", finetuning_ok)


if __name__ == "__main__":
    main()