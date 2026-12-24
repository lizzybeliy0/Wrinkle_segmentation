from pathlib import Path
import sys
import csv
import time
import random
import argparse

import torch
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from unet.unet_model import UNet
from datasets.ffhq_dataset import WeakWrinkleDataset
from utils.losses import pretraining_mse_loss


# Пути к данным
DATA_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset"
)

SPLITS_DIR = PROJECT_DIR / "splits"

# Папки сохранения
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "pretraining_unet_pilot"

RESULTS_DIR = PROJECT_DIR / "results" / "pretraining_pilot"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42


def parse_args():

    parser = argparse.ArgumentParser()

    # Пока используем небольшую выборку
    parser.add_argument("--epochs", type=int, default=1)

    parser.add_argument("--limit-train", type=int, default=128)

    parser.add_argument("--limit-val", type=int, default=32)

    parser.add_argument("--batch-size", type=int, default=1)

    return parser.parse_args()


def select_subset(dataset, limit, seed):
    """
    Выбирает случайное подмножество данных.

    Если limit = 0, используется весь Dataset.
    """

    if limit <= 0 or limit >= len(dataset):
        return dataset

    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:limit].tolist()

    return Subset(dataset, indices)


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    global_step,
    best_val_loss
):

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "seed": SEED,
        "image_size": 1024,
        "batch_size": 1,
        "precision": "FP32",
    }

    torch.save(checkpoint, path)


def train_one_epoch(model, loader, optimizer, global_step):

    model.train()

    total_loss = 0.0
    samples = 0

    for batch_idx, (images, textures, image_ids) in enumerate(loader):

        images = images.to(DEVICE, non_blocking=True)

        textures = textures.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Прямой проход
        predictions = model(images)

        # MSE Loss
        loss = pretraining_mse_loss(
            predictions,
            textures
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Loss содержит NaN или Inf. ID: {image_ids}"
            )

        # Обратное распространение ошибки
        loss.backward()

        # Проверяем градиенты
        for parameter in model.parameters():

            if parameter.grad is not None:

                if not torch.isfinite(parameter.grad).all().item():
                    raise RuntimeError(
                        f"Некорректные градиенты. ID: {image_ids}"
                    )

        # Обновляем веса
        optimizer.step()

        batch_loss = loss.item()

        total_loss += batch_loss * images.size(0)

        samples += images.size(0)

        global_step += 1

        # Выводим прогресс
        if (batch_idx + 1) % 16 == 0 or batch_idx + 1 == len(loader):

            average_loss = total_loss / samples

            print(
                f"Batch {batch_idx + 1}/{len(loader)} | "
                f"Loss: {batch_loss:.6f} | "
                f"Average Loss: {average_loss:.6f}"
            )

    return total_loss / samples, global_step


@torch.inference_mode()
def validate(model, loader):

    model.eval()

    total_loss = 0.0
    samples = 0

    for images, textures, image_ids in loader:

        images = images.to(DEVICE, non_blocking=True)

        textures = textures.to(DEVICE, non_blocking=True)

        predictions = model(images)

        loss = pretraining_mse_loss(
            predictions,
            textures
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Validation Loss содержит NaN или Inf: {image_ids}"
            )

        total_loss += loss.item() * images.size(0)

        samples += images.size(0)

    return total_loss / samples


def main():

    args = parse_args()

    if args.epochs < 1:
        raise ValueError("Количество эпох должно быть не меньше 1.")

    if args.batch_size != 1:
        raise ValueError(
            "В пилотной версии пока используем batch size 1."
        )

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    print("=" * 60)
    print("WEAKLY SUPERVISED PRETRAINING")
    print("=" * 60)

    print("Устройство:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Разрешение: 1024 x 1024")
    print("Batch size: 1")
    print("Точность: FP32")
    print("Эпох:", args.epochs)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Создаём Dataset
    train_dataset = WeakWrinkleDataset(
        images_dir=r"F:\diplom\datasets\ffhq-dataset\images1024x1024",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        split_file=SPLITS_DIR / "weak_train.txt",
        image_size=None
    )

    val_dataset = WeakWrinkleDataset(
        images_dir=r"F:\diplom\datasets\ffhq-dataset\images1024x1024",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        split_file=SPLITS_DIR / "weak_val.txt",
        image_size=None
    )

    # Ограничиваем объём пилотного эксперимента
    train_dataset = select_subset(
        train_dataset,
        args.limit_train,
        SEED
    )

    val_dataset = select_subset(
        val_dataset,
        args.limit_val,
        SEED + 1
    )

    print("\nTrain samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    # Создаём U-Net
    model = UNet(
        n_channels=3,
        n_classes=1,
        bilinear=True
    ).to(DEVICE)

    # Оптимизатор из статьи
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        betas=(0.9, 0.999),
        weight_decay=0.05,
        foreach=False
    )

    # SGDR: начальный период 100 эпох, далее удвоение.
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=100,
        T_mult=2,
        eta_min=0.0
    )

    history_path = RESULTS_DIR / "history.csv"

    # Создаём CSV для истории
    with open(
        history_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "learning_rate",
            "epoch_seconds",
            "peak_memory_gb"
        ])

    best_val_loss = float("inf")
    global_step = 0

    # Запускаем обучение
    for epoch in range(1, args.epochs + 1):

        print("\n" + "=" * 60)
        print(f"EPOCH {epoch}/{args.epochs}")
        print("=" * 60)

        start_time = time.perf_counter()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        train_loss, global_step = train_one_epoch(
            model,
            train_loader,
            optimizer,
            global_step
        )

        val_loss = validate(
            model,
            val_loader
        )

        scheduler.step(epoch)

        epoch_seconds = time.perf_counter() - start_time

        learning_rate = optimizer.param_groups[0]["lr"]

        if torch.cuda.is_available():

            torch.cuda.synchronize()

            peak_memory = (
                torch.cuda.max_memory_allocated() / 1024**3
            )

        else:
            peak_memory = 0.0

        print("\nРЕЗУЛЬТАТ ЭПОХИ")
        print(f"Train Loss: {train_loss:.6f}")
        print(f"Validation Loss: {val_loss:.6f}")
        print(f"Learning Rate: {learning_rate:.8f}")
        print(f"Время эпохи: {epoch_seconds / 60:.2f} мин.")
        print(f"Пиковая память: {peak_memory:.2f} GB")

        # Сохраняем последнее состояние
        save_checkpoint(
            CHECKPOINT_DIR / "last.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            global_step,
            best_val_loss
        )

        # Сохраняем лучшую модель
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_checkpoint(
                CHECKPOINT_DIR / "best_val.pth",
                model,
                optimizer,
                scheduler,
                epoch,
                global_step,
                best_val_loss
            )

            print("Сохранена лучшая модель!")

        # Записываем историю
        with open(
            history_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                epoch,
                train_loss,
                val_loss,
                learning_rate,
                epoch_seconds,
                peak_memory
            ])

    print("\nПилотное обучение завершено!")

    print("Последняя модель:", CHECKPOINT_DIR / "last.pth")

    print("Лучшая модель:", CHECKPOINT_DIR / "best_val.pth")

    print("История обучения:", history_path)


if __name__ == "__main__":
    main()