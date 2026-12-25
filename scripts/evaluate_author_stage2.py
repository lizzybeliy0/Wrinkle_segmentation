# evaluate_author_stage2.py
from pathlib import Path
import sys
import csv

import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from unet.unet_model import UNet
from datasets.ffhq_dataset import ManualWrinkleDataset
from torch.utils.data import DataLoader


# Пути
DATA_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset"
)

CHECKPOINT = (
    PROJECT_DIR
    / "checkpoints"
    / "authors_release"
    / "stage2_unet.pth"
)

SPLIT_FILE = PROJECT_DIR / "splits" / "manual_test.txt"

OUTPUT_DIR = (
    PROJECT_DIR
    / "results"
    / "authors_stage2_test"
)

PREDICTIONS_DIR = OUTPUT_DIR / "predictions"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def calculate_metrics(prediction, target):
    """Рассчитывает метрики для одного изображения."""

    pred = prediction == 1
    true = target == 1

    tp = int((pred & true).sum())
    fp = int((pred & ~true).sum())
    fn = int((~pred & true).sum())
    tn = int((~pred & ~true).sum())

    def divide(a, b):
        return a / b if b > 0 else 0.0

    iou = divide(tp, tp + fp + fn)

    dice = divide(2 * tp, 2 * tp + fp + fn)

    precision = divide(tp, tp + fp)

    recall = divide(tp, tp + fn)

    accuracy = divide(tp + tn, tp + tn + fp + fn)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "IoU": iou,
        "Dice": dice,
        "Precision": precision,
        "Recall": recall,
        "Accuracy": accuracy,
    }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ОЦЕНКА ОПУБЛИКОВАННОЙ МОДЕЛИ MOON ET AL.")
    print("=" * 60)

    print("Устройство:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # ------------------------------------------
    # Загружаем тестовую выборку
    # ------------------------------------------

    dataset = ManualWrinkleDataset(
        masked_images_dir=DATA_DIR / "masked_face_images",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        manual_masks_dir=DATA_DIR / "data" / "manual_wrinkle_masks",
        split_file=SPLIT_FILE,
        image_size=None
    )

    if len(dataset) != 100:
        raise ValueError(
            f"Ожидалось 100 тестовых изображений, найдено {len(dataset)}"
        )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    print("Тестовых изображений:", len(dataset))

    # ------------------------------------------
    # Загружаем Stage 2 U-Net
    # ------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model = UNet(
        n_channels=4,
        n_classes=2,
        bilinear=True
    )

    # Получаем веса модели
    state_dict = checkpoint["model"]

    # Удаляем префикс module., добавленный DataParallel
    state_dict = {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }

    # Загружаем веса с полной проверкой соответствия
    model.load_state_dict(
        state_dict,
        strict=True
    )

    print("Все веса авторской U-Net успешно загружены!")

    model = model.to(DEVICE)
    model.eval()

    print("Checkpoint успешно загружен.")

    if "epoch" in checkpoint:
        print("Epoch checkpoint:", checkpoint["epoch"])

    if "max_val_score" in checkpoint:
        print("Авторский max_val_score:", checkpoint["max_val_score"])

    # ------------------------------------------
    # Выполняем предсказания
    # ------------------------------------------

    all_metrics = []

    totals = {
        "TP": 0,
        "FP": 0,
        "FN": 0,
        "TN": 0
    }

    examples = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():

        for index, (inputs, masks, image_ids) in enumerate(loader):

            inputs = inputs.to(DEVICE)

            # Выход U-Net: [1, 2, 1024, 1024]
            logits = model(inputs)

            # Как в оригинальном inference.py:
            # выбираем класс с максимальной вероятностью
            predictions = logits.argmax(dim=1)

            prediction = predictions[0].cpu().numpy().astype(bool)

            target = masks[0].cpu().numpy().astype(bool)

            image_id = image_ids[0]

            metrics = calculate_metrics(
                prediction,
                target
            )

            metrics["ID"] = image_id

            all_metrics.append(metrics)

            for key in totals:
                totals[key] += metrics[key]

            # Сохраняем бинарную маску
            prediction_image = (
                prediction.astype(np.uint8) * 255
            )

            from PIL import Image

            Image.fromarray(prediction_image).save(
                PREDICTIONS_DIR / f"{image_id}_mask.png"
            )

            # Первые 6 изображений сохраним для визуального анализа
            if len(examples) < 6:

                rgb = (
                    inputs[0, :3]
                    .cpu()
                    .permute(1, 2, 0)
                    .numpy()
                )

                rgb = np.clip(
                    (rgb + 1.0) * 127.5,
                    0,
                    255
                ).astype(np.uint8)

                examples.append((
                    image_id,
                    rgb,
                    target,
                    prediction
                ))

            if (index + 1) % 10 == 0:
                print(
                    f"Обработано: {index + 1}/{len(dataset)}"
                )

    # ------------------------------------------
    # Micro-метрики
    # ------------------------------------------

    micro = calculate_metrics_from_totals(totals)

    # ------------------------------------------
    # Macro-метрики
    # ------------------------------------------

    metric_names = [
        "IoU",
        "Dice",
        "Precision",
        "Recall",
        "Accuracy"
    ]

    macro = {
        name: float(np.mean([
            item[name] for item in all_metrics
        ]))
        for name in metric_names
    }

    # ------------------------------------------
    # Вывод результатов
    # ------------------------------------------

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ НА ТЕСТОВОЙ ВЫБОРКЕ")
    print("=" * 60)

    print("\nMACRO — среднее по изображениям:")

    for name in metric_names:
        print(f"{name}: {macro[name]:.6f}")

    print("\nMICRO — по суммарному числу пикселей:")

    for name in metric_names:
        print(f"{name}: {micro[name]:.6f}")

    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"\nПиковая память GPU: {peak:.2f} GB")

    # ------------------------------------------
    # Сохраняем CSV
    # ------------------------------------------

    csv_path = OUTPUT_DIR / "per_image_metrics.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "ID",
                "TP",
                "FP",
                "FN",
                "TN",
                "IoU",
                "Dice",
                "Precision",
                "Recall",
                "Accuracy"
            ]
        )

        writer.writeheader()
        writer.writerows(all_metrics)

    summary_path = OUTPUT_DIR / "summary.txt"

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("AUTHOR STAGE 2 U-NET\n")
        file.write("Test images: 100\n\n")

        file.write("MACRO:\n")

        for name in metric_names:
            file.write(f"{name}: {macro[name]:.6f}\n")

        file.write("\nMICRO:\n")

        for name in metric_names:
            file.write(f"{name}: {micro[name]:.6f}\n")

    # ------------------------------------------
    # Сохраняем визуализации
    # ------------------------------------------

    fig, axes = plt.subplots(
        len(examples),
        4,
        figsize=(16, 4 * len(examples))
    )

    for i, (image_id, rgb, target, prediction) in enumerate(examples):

        overlay = rgb.copy()

        tp = prediction & target
        fp = prediction & ~target
        fn = ~prediction & target

        # Зелёный — правильно найденные морщины
        overlay[tp] = [0, 255, 0]

        # Красный — ложные срабатывания
        overlay[fp] = [255, 0, 0]

        # Синий — пропущенные морщины
        overlay[fn] = [0, 0, 255]

        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title(f"RGB: {image_id}")

        axes[i, 1].imshow(target, cmap="gray")
        axes[i, 1].set_title("Ground Truth")

        axes[i, 2].imshow(prediction, cmap="gray")
        axes[i, 2].set_title("Prediction")

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title("Overlay: TP / FP / FN")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "qualitative_examples.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\nСохранены результаты:")
    print("Предсказания:", PREDICTIONS_DIR)
    print("Метрики:", csv_path)
    print("Сводка:", summary_path)
    print("Визуализация:", OUTPUT_DIR / "qualitative_examples.png")


def calculate_metrics_from_totals(totals):

    tp = totals["TP"]
    fp = totals["FP"]
    fn = totals["FN"]
    tn = totals["TN"]

    def divide(a, b):
        return a / b if b > 0 else 0.0

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)

    return {
        "IoU": divide(tp, tp + fp + fn),
        "Dice": divide(2 * tp, 2 * tp + fp + fn),
        "Precision": precision,
        "Recall": recall,
        "Accuracy": divide(tp + tn, tp + tn + fp + fn)
    }


if __name__ == "__main__":
    main()