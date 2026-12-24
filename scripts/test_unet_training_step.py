# test_unet_training_step.py just test that i can study my CNN on my GTX 1660 Ti
from pathlib import Path
import sys
import gc

import torch
import torch.nn.functional as F

# Подключаем корень проекта
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from unet.unet_model import UNet
from datasets.ffhq_dataset import (
    WeakWrinkleDataset,
    ManualWrinkleDataset
)


# Путь к датасету
DATA_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset"
)

SPLITS_DIR = PROJECT_DIR / "splits"

DEVICE = torch.device("cuda")


def print_gpu_memory():
    """Показывает расход видеопамяти."""

    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    peak = torch.cuda.max_memory_allocated() / 1024**3
    free, total = torch.cuda.mem_get_info()

    print(f"Текущая занятая память: {allocated:.2f} GB")
    print(f"Зарезервировано PyTorch: {reserved:.2f} GB")
    print(f"Пиковая память: {peak:.2f} GB")
    print(f"Свободная память GPU: {free / 1024**3:.2f} GB")


def test_training_step(name, input_tensor, target_tensor,
                       in_channels, out_channels, task):

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    model = None
    optimizer = None
    scaler = None
    prediction = None
    loss = None

    try:
        # Создаём оригинальную U-Net
        model = UNet(
            n_channels=in_channels,
            n_classes=out_channels,
            bilinear=True
        ).to(DEVICE)

        model.train()

        # Переносим один пример на GPU
        x = input_tensor.unsqueeze(0).to(DEVICE)
        target = target_tensor.unsqueeze(0).to(DEVICE)

        # Оптимизатор — только для проверки шага обучения
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=1e-4
        )

        # Масштабирование градиентов для FP16
        scaler = torch.amp.GradScaler("cuda")

        torch.cuda.reset_peak_memory_stats()

        optimizer.zero_grad(set_to_none=True)

        # Прямой проход в Mixed Precision
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            prediction = model(x)

        # Loss вычисляем в FP32 для устойчивости
        if task == "pretraining":
            loss = F.mse_loss(
                prediction.float(),
                target.float()
            )

        elif task == "finetuning":
            loss = F.cross_entropy(
                prediction.float(),
                target.long()
            )

        else:
            raise ValueError(f"Неизвестный тип задачи: {task}")

        # Обратное распространение ошибки
        scaler.scale(loss).backward()

        # Один шаг оптимизатора
        scaler.step(optimizer)
        scaler.update()

        torch.cuda.synchronize()

        print("Вход:", tuple(x.shape))
        print("Предсказание:", tuple(prediction.shape))
        print("Loss:", loss.item())
        print_gpu_memory()

        print("\nУспех: один шаг обучения выполнен!")

        return True

    except torch.cuda.OutOfMemoryError:
        print("\nНЕДОСТАТОЧНО ВИДЕОПАМЯТИ!")
        return False

    except Exception as error:
        print("\nОшибка:", repr(error))
        return False

    finally:
        # Освобождаем память перед следующим тестом
        model = None
        optimizer = None
        scaler = None
        prediction = None
        loss = None

        gc.collect()
        torch.cuda.empty_cache()


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна!")

    print("GPU:", torch.cuda.get_device_name(0))

    free, total = torch.cuda.mem_get_info()

    print(f"Всего видеопамяти: {total / 1024**3:.2f} GB")
    print(f"Свободно сейчас: {free / 1024**3:.2f} GB")

    # ------------------------------------------------
    # 1. Получаем настоящий пример для Pretraining
    # ------------------------------------------------

    print("\nЗагружаем данные Pretraining...")

    weak_dataset = WeakWrinkleDataset(
        images_dir=r"F:\diplom\datasets\ffhq-dataset\images1024x1024",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        split_file=SPLITS_DIR / "weak_train.txt",
        image_size=None
    )

    weak_image, weak_texture, weak_id = weak_dataset[0]

    print("ID:", weak_id)

    pretraining_ok = test_training_step(
        name="PRETRAINING: RGB -> Texture Map",
        input_tensor=weak_image,
        target_tensor=weak_texture,
        in_channels=3,
        out_channels=1,
        task="pretraining"
    )

    del weak_dataset, weak_image, weak_texture
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------
    # 2. Получаем настоящий пример для Fine-tuning
    # ------------------------------------------------

    print("\nЗагружаем данные Fine-tuning...")

    manual_dataset = ManualWrinkleDataset(
        masked_images_dir=DATA_DIR / "masked_face_images",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        manual_masks_dir=DATA_DIR / "data" / "manual_wrinkle_masks",
        split_file=SPLITS_DIR / "manual_train.txt",
        image_size=None
    )

    manual_input, manual_mask, manual_id = manual_dataset[0]

    print("ID:", manual_id)

    finetuning_ok = test_training_step(
        name="FINETUNING: RGB + Texture -> Wrinkle Mask",
        input_tensor=manual_input,
        target_tensor=manual_mask,
        in_channels=4,
        out_channels=2,
        task="finetuning"
    )

    print("\n" + "=" * 55)
    print("ИТОГ ПРОВЕРКИ")
    print("=" * 55)

    print("Pretraining:", "УСПЕХ" if pretraining_ok else "НЕ ПРОШЁЛ")
    print("Fine-tuning:", "УСПЕХ" if finetuning_ok else "НЕ ПРОШЁЛ")

    if pretraining_ok and finetuning_ok:
        print("\nОба варианта U-Net выполнили шаг обучения на 1024x1024!")
    else:
        print("\nНужно подобрать настройки экономии видеопамяти.")

    print("\nПолноценное обучение пока НЕ запускалось.")


if __name__ == "__main__":
    main()