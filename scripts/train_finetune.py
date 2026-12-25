# train_finetune.py
import argparse
import csv
import random
import sys
import time
import math
from pathlib import Path

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader


# ==========================================================
# 1. ПУТИ И НАСТРОЙКИ
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from unet.unet_model import UNet


DATA_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset"
)

RGB_DIR = DATA_DIR / "masked_face_images"

TEXTURE_DIR = (
    DATA_DIR / "data" / "weak_wrinkle_masks"
)

MASK_DIR = (
    DATA_DIR / "data" / "manual_wrinkle_masks"
)

INIT_CHECKPOINT = (
    PROJECT_DIR
    / "checkpoints"
    / "finetuning_initialization"
    / "unet_4ch_from_stage1.pth"
)

CHECKPOINT_DIR = (
    PROJECT_DIR
    / "checkpoints"
    / "finetuning_unet_4ch"
)

RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "finetuning_unet_4ch"
)

IMG_SIZE = 1024 # as Moon et al
BATCH_SIZE = 1 # not as Moon et al
ACCUMULATION_STEPS = 14 # made batch size a little bit as Moon

LEARNING_RATE = 0.0001 # as Moon et al
WEIGHT_DECAY = 0.05 # as Moon et al

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================================
# 2. АРГУМЕНТЫ КОМАНДНОЙ СТРОКИ
# ==========================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=3
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    return parser.parse_args()


# ==========================================================
# 3. ВОСПРОИЗВОДИМОСТЬ
# ==========================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ==========================================================
# 4. ПОИСК ФАЙЛОВ РАЗДЕЛЕНИЯ
# ==========================================================

def find_split(filename):

    candidates = [
        PROJECT_DIR / "splits" / filename,
        PROJECT_DIR / "data" / "splits" / filename,
        PROJECT_DIR / "data" / filename,
        PROJECT_DIR / filename
    ]

    found = [
        path for path in candidates
        if path.is_file()
    ]

    if len(found) != 1:
        raise RuntimeError(
            f"Нужен ровно один файл {filename}. "
            f"Найдено: {found}"
        )

    return found[0]


def read_ids(path):

    ids = [
        line.strip()
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    if len(ids) != len(set(ids)):
        raise ValueError(
            f"Дубликаты в файле {path}"
        )

    return ids


# ==========================================================
# 5. DATASET
# ==========================================================

class FineTuneDataset(Dataset):

    def __init__(self, ids, augment=False):

        self.ids = ids
        self.samples = []
        self.augment = augment

        for image_id in ids:

            folder = (
                f"{int(image_id) // 1000 * 1000:05d}"
            )

            rgb_path = (
                RGB_DIR / f"{image_id}.png"
            )

            texture_path = (
                TEXTURE_DIR
                / folder
                / f"{image_id}.png"
            )

            mask_path = (
                MASK_DIR / f"{image_id}.png"
            )

            for path in (
                rgb_path,
                texture_path,
                mask_path
            ):

                if not path.is_file():
                    raise FileNotFoundError(path)

            self.samples.append(
                (
                    rgb_path,
                    texture_path,
                    mask_path
                )
            )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        rgb_path, texture_path, mask_path = (
            self.samples[index]
        )

        with Image.open(rgb_path) as image:

            rgb = image.convert("RGB").resize(
                (IMG_SIZE, IMG_SIZE),
                Image.Resampling.BILINEAR
            )

            rgb = np.array(
                rgb,
                dtype=np.float32
            )

        with Image.open(texture_path) as image:

            texture = image.convert("L").resize(
                (IMG_SIZE, IMG_SIZE),
                Image.Resampling.BILINEAR
            )

            texture = np.array(
                texture,
                dtype=np.float32
            )

        with Image.open(mask_path) as image:

            mask = image.convert("L").resize(
                (IMG_SIZE, IMG_SIZE),
                Image.Resampling.NEAREST
            )

            mask = np.array(mask)

        # Синхронная аугментация
        if self.augment and random.random() < 0.5:

            rgb = np.flip(rgb, axis=1).copy()

            texture = np.flip(
                texture, axis=1
            ).copy()

            mask = np.flip(mask, axis=1).copy()

        # Нормализация в диапазон [-1, 1]

        rgb = rgb / 127.5 - 1.0

        texture = texture / 127.5 - 1.0

        # HWC -> CHW

        rgb = rgb.transpose(2, 0, 1)

        texture = texture[np.newaxis, ...]

        # Объединение RGB и Texture

        inputs = np.concatenate(
            [rgb, texture],
            axis=0
        )

        # Бинарная ручная маска

        mask = (mask > 127).astype(np.int64)

        return (
            torch.from_numpy(inputs),
            torch.from_numpy(mask)
        )


# ==========================================================
# 6. ФУНКЦИЯ ПОТЕРЬ
# ==========================================================

def soft_dice_loss(logits, targets):

    probabilities = torch.softmax(logits, dim=1)

    targets_one_hot = torch.nn.functional.one_hot(
        targets,
        num_classes=2
    )

    targets_one_hot = targets_one_hot.permute(
        0, 3, 1, 2
    ).float()

    intersection = (
        probabilities * targets_one_hot
    ).sum(dim=(2, 3))

    denominator = (
        probabilities.sum(dim=(2, 3))
        + targets_one_hot.sum(dim=(2, 3))
    )

    smooth = 1e-6

    dice = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    return 1.0 - dice.mean()


# ==========================================================

def get_learning_rate(epoch):

    epoch_index = epoch - 1

    if epoch_index < 50:

        cycle_position = epoch_index
        cycle_length = 50
        max_lr = LEARNING_RATE

    else:

        cycle_position = epoch_index - 50
        cycle_length = 100
        max_lr = LEARNING_RATE * 0.9

    return max_lr * 0.5 * (
        1.0 + math.cos(
            math.pi * cycle_position / cycle_length
        )
    )

# ==========================================================
# 7. ОБУЧЕНИЕ ОДНОЙ ЭПОХИ
# ==========================================================

def train_one_epoch(model, loader, optimizer):

    model.train()

    total_loss = 0.0
    num_batches = len(loader)
    optimizer_steps = 0

    optimizer.zero_grad(set_to_none=True)

    for step, (inputs, targets) in enumerate(
        loader,
        start=1
    ):

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        # Прямой проход
        logits = model(inputs)

        loss = soft_dice_loss(logits, targets)

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Некорректный Loss на шаге {step}"
            )

        total_loss += loss.item()

        # Размер текущей группы накопления
        group_start = (
            (step - 1) // ACCUMULATION_STEPS
        ) * ACCUMULATION_STEPS

        group_size = min(
            ACCUMULATION_STEPS,
            num_batches - group_start
        )

        # Накопление градиентов
        scaled_loss = loss / group_size

        scaled_loss.backward()

        # Обновляем веса после группы изображений
        if (
            step % ACCUMULATION_STEPS == 0
            or step == num_batches
        ):

            for parameter in model.parameters():

                if parameter.grad is not None:

                    if not torch.isfinite(
                        parameter.grad
                    ).all().item():

                        raise RuntimeError(
                            f"NaN или Inf в градиентах: {step}"
                        )

            optimizer.step()

            optimizer.zero_grad(set_to_none=True)

            optimizer_steps += 1

        if step % 25 == 0 or step == num_batches:

            print(
                f"Batch {step}/{num_batches} | "
                f"Loss: {loss.item():.6f} | "
                f"Average Loss: "
                f"{total_loss / step:.6f} | "
                f"Optimizer steps: {optimizer_steps}",
                flush=True
            )

    print(
        f"Всего обновлений весов: {optimizer_steps}"
    )

    return total_loss / num_batches


# ==========================================================
# 8. ВАЛИДАЦИЯ
# ==========================================================

@torch.inference_mode()
def validate(model, loader):

    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    total_precision = 0.0
    total_recall = 0.0

    count = 0

    for inputs, targets in loader:

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        logits = model(inputs)

        loss = soft_dice_loss(
            logits,
            targets
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Некорректный Validation Loss"
            )

        prediction = logits.argmax(dim=1)

        total_loss += (
            loss.item() * inputs.size(0)
        )

        for pred, target in zip(
            prediction,
            targets
        ):

            pred = pred.bool()
            target = target.bool()

            tp = (
                pred & target
            ).sum().item()

            fp = (
                pred & ~target
            ).sum().item()

            fn = (
                ~pred & target
            ).sum().item()

            dice_den = 2 * tp + fp + fn
            iou_den = tp + fp + fn

            dice = (
                2 * tp / dice_den
                if dice_den > 0 else 1.0
            )

            iou = (
                tp / iou_den
                if iou_den > 0 else 1.0
            )

            precision = (
                tp / (tp + fp)
                if tp + fp > 0 else 0.0
            )

            recall = (
                tp / (tp + fn)
                if tp + fn > 0 else 0.0
            )

            total_dice += dice
            total_iou += iou

            total_precision += precision
            total_recall += recall

            count += 1

    return {
        "val_loss": total_loss / count,
        "val_dice": total_dice / count,
        "val_iou": total_iou / count,
        "val_precision": total_precision / count,
        "val_recall": total_recall / count
    }


# ==========================================================
# 9. СОХРАНЕНИЕ CHECKPOINT
# ==========================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_dice
):

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_dice": best_dice,
        "n_channels": 4,
        "n_classes": 2,
        "bilinear": True,
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS,
        "initial_learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "loss_type": "soft_dice_all_classes",
        "augmentation": "horizontal_flip_p0.5",
        "scheduler": "cosine_restart_50_100",
        "seed": SEED
    }

    # Сначала временный файл, затем замена.
    # Защита предыдущего checkpoint от
    # прерывания процесса во время записи.

    temp_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temp_path)

    temp_path.replace(path)


# ==========================================================
# 10. ОСНОВНАЯ ПРОГРАММА
# ==========================================================

def main():

    args = parse_args()

    if args.epochs < 1:
        raise ValueError(
            "Количество эпох должно быть больше 0"
        )

    set_seed(SEED)

    if DEVICE.type != "cuda":
        raise RuntimeError(
            "CUDA недоступна. Обучение остановлено."
        )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    history_path = RESULTS_DIR / "history.csv"

    last_path = CHECKPOINT_DIR / "last.pth"

    best_path = CHECKPOINT_DIR / "best_val.pth"

    if not args.resume and any(
        p.exists()
        for p in (history_path, last_path, best_path)
    ):

        raise RuntimeError(
            "Результаты обучения уже существуют. "
            "Используй --resume для продолжения."
        )

    print("=" * 60)
    print("SUPERVISED FINE-TUNING — U-NET 4CH")
    print("=" * 60)

    print("Устройство:", DEVICE)
    print("GPU:", torch.cuda.get_device_name(0))

    print("Разрешение:", IMG_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Точность: FP32")

    print("Learning rate:", LEARNING_RATE)
    print("Loss: Soft Dice Loss")

    # Читаем ранее подготовленные выборки

    train_ids = read_ids(
        find_split("manual_train.txt")
    )

    val_ids = read_ids(
        find_split("manual_val.txt")
    )

    test_ids = read_ids(
        find_split("manual_test.txt")
    )

    assert len(train_ids) == 800
    assert len(val_ids) == 100
    assert len(test_ids) == 100

    assert not set(train_ids) & set(val_ids)
    assert not set(train_ids) & set(test_ids)
    assert not set(val_ids) & set(test_ids)

    train_dataset = FineTuneDataset(
        train_ids,
        augment=True
    )

    val_dataset = FineTuneDataset(
        val_ids,
        augment=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nTrain:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Test: 100 — не используется при обучении")

    # Создаём архитектуру

    model = UNet(
        n_channels=4,
        n_classes=2,
        bilinear=True
    )

    start_epoch = 1
    best_dice = -1.0

    if args.resume:

        checkpoint = torch.load(
            last_path,
            map_location="cpu",
            weights_only=True
        )

        start_epoch = checkpoint["epoch"] + 1

        best_dice = checkpoint["best_val_dice"]

        print(
            "\nПродолжаем обучение с эпохи:",
            start_epoch
        )

    else:

        checkpoint = torch.load(
            INIT_CHECKPOINT,
            map_location="cpu",
            weights_only=True
        )

        print(
            "\nЗагружена модель, "
            "инициализированная весами Stage 1"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    if args.resume:

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    del checkpoint

    # Подготовка CSV с историей обучения

    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_dice",
        "val_iou",
        "val_precision",
        "val_recall",
        "learning_rate",
        "epoch_seconds",
        "peak_memory_gb"
    ]

    if not history_path.exists():

        with open(
            history_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

    # args.epochs — итоговое число эпох

    for epoch in range(
        start_epoch,
        args.epochs + 1
    ):

        current_lr = get_learning_rate(epoch)

        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        print(f"Learning rate: {current_lr:.10f}")

        print("\n" + "=" * 60)

        print(
            f"EPOCH {epoch}/{args.epochs}"
        )

        print("=" * 60)

        # Воспроизводимый порядок изображений

        set_seed(SEED + epoch)

        generator = torch.Generator()
        generator.manual_seed(SEED + epoch)

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=generator
        )

        torch.cuda.reset_peak_memory_stats()

        start_time = time.perf_counter()

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer
        )

        print("\nВыполняется валидация...")

        metrics = validate(
            model,
            val_loader
        )

        torch.cuda.synchronize()

        epoch_seconds = (
            time.perf_counter() - start_time
        )

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print("\nРЕЗУЛЬТАТ ЭПОХИ")

        print(
            f"Train Loss: {train_loss:.6f}"
        )

        for name, value in metrics.items():

            print(f"{name}: {value:.6f}")

        print(
            f"Время эпохи: "
            f"{epoch_seconds / 60:.2f} мин."
        )

        print(
            f"Пиковая память: "
            f"{peak_memory:.2f} GB"
        )

        # Выбираем лучшую модель по Dice

        improved = (
            metrics["val_dice"] > best_dice
        )

        if improved:

            best_dice = metrics["val_dice"]

            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                best_dice
            )

            print("Сохранена лучшая модель!")

        # Сохраняем последнюю эпоху

        save_checkpoint(
            last_path,
            model,
            optimizer,
            epoch,
            best_dice
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **metrics,
            "learning_rate":
                optimizer.param_groups[0]["lr"],
            "epoch_seconds": epoch_seconds,
            "peak_memory_gb": peak_memory
        }

        with open(
            history_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writerow(row)

        print("Checkpoint сохранён.")

    print("\n" + "=" * 60)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 60)

    print("Лучший Validation Dice:", best_dice)

    print("Лучшая модель:", best_path)
    print("Последняя модель:", last_path)
    print("История обучения:", history_path)


if __name__ == "__main__":
    main()
