# visualize_finetune_predictions.py 
import csv
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import DataLoader


# ==========================================================
# 1. ИМПОРТ ИЗ НАШЕЙ ПРОГРАММЫ ОБУЧЕНИЯ
# ==========================================================

from train_finetune import (
    PROJECT_DIR,
    DATA_DIR,
    DEVICE,
    IMG_SIZE,
    UNet,
    FineTuneDataset,
    find_split,
    read_ids,
    set_seed,
    soft_dice_loss
)


# ==========================================================
# 2. ПУТИ И НАСТРОЙКИ
# ==========================================================

CHECKPOINT_DIR = (
    PROJECT_DIR / "checkpoints" / "finetuning_unet_4ch"
)

ORIGINAL_RGB_DIR = DATA_DIR / "face_images"

OUTPUT_DIR = (
    PROJECT_DIR / "results" / "finetuning_comparison_val"
)

MODELS = {
    "epoch10": {
        "name": "U-Net: 10 epochs",
        "path": CHECKPOINT_DIR / "best_epoch10.pth",
        "key": "model_state_dict"
    },

    "epoch30": {
        "name": "U-Net: 30 epochs",
        "path": CHECKPOINT_DIR / "best_epoch30.pth",
        "key": "model_state_dict"
    },

    "author": {
        "name": "Moon et al.",
        "path": (
            PROJECT_DIR
            / "checkpoints"
            / "authors_release"
            / "stage2_unet.pth"
        ),
        "key": "model"
    }
}

METRIC_NAMES = [
    "IoU",
    "Dice",
    "Precision",
    "Recall",
    "Accuracy"
]

NUM_EXAMPLES = 6
SEED = 42


# ==========================================================
# 3. ЗАГРУЗКА МОДЕЛИ
# ==========================================================

def load_model(config):

    checkpoint = torch.load(
        config["path"],
        map_location="cpu",
        weights_only=True
    )

    model = UNet(
        n_channels=4,
        n_classes=2,
        bilinear=True
    )

    state_dict = checkpoint[config["key"]]

    # Удаляем префикс DataParallel, если он существует
    state_dict = {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(
        state_dict,
        strict=True
    )

    epoch = checkpoint.get("epoch", "unknown")

    print("Checkpoint epoch:", epoch)

    if "best_val_dice" in checkpoint:
        print(
            "Saved best Dice:",
            checkpoint["best_val_dice"]
        )

    del checkpoint
    del state_dict

    model = model.to(DEVICE)
    model.eval()

    return model, epoch


# ==========================================================
# 4. РАСЧЁТ МЕТРИК
# ==========================================================

def metrics_from_counts(tp, fp, fn, tn):

    iou_den = tp + fp + fn
    dice_den = 2 * tp + fp + fn

    return {
        "IoU": (
            tp / iou_den
            if iou_den > 0 else 1.0
        ),

        "Dice": (
            2 * tp / dice_den
            if dice_den > 0 else 1.0
        ),

        "Precision": (
            tp / (tp + fp)
            if tp + fp > 0 else 0.0
        ),

        "Recall": (
            tp / (tp + fn)
            if tp + fn > 0 else 0.0
        ),

        "Accuracy": (
            (tp + tn) / (tp + tn + fp + fn)
        )
    }


def calculate_metrics(prediction, target):

    pred = prediction.astype(bool)
    true = target.astype(bool)

    tp = int((pred & true).sum())
    fp = int((pred & ~true).sum())
    fn = int((~pred & true).sum())
    tn = int((~pred & ~true).sum())

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,

        **metrics_from_counts(tp, fp, fn, tn)
    }


# ==========================================================
# 5. ОЦЕНКА ОДНОЙ МОДЕЛИ
# ==========================================================

@torch.inference_mode()
def evaluate_model(model_key, config, dataset, loader):

    print("\n" + "=" * 60)
    print(config["name"])
    print("=" * 60)

    model, epoch = load_model(config)

    prediction_dir = (
        OUTPUT_DIR / f"predictions_{model_key}"
    )

    prediction_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []
    total_loss = 0.0

    totals = {
        "TP": 0,
        "FP": 0,
        "FN": 0,
        "TN": 0
    }

    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    for index, (inputs, targets) in enumerate(loader):

        image_id = dataset.ids[index]

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        # Получаем два выходных канала
        logits = model(inputs)

        if not torch.isfinite(logits).all().item():
            raise RuntimeError(
                f"NaN или Inf: {image_id}"
            )

        loss = soft_dice_loss(logits, targets)
        total_loss += loss.item()

        # Преобразуем выход в бинарную маску
        prediction = (
            logits.argmax(dim=1)[0]
            .cpu()
            .numpy()
            .astype(bool)
        )

        target = (
            targets[0]
            .cpu()
            .numpy()
            .astype(bool)
        )

        metrics = calculate_metrics(
            prediction,
            target
        )

        row = {
            "Model": model_key,
            "Epoch": epoch,
            "ID": image_id,
            "Loss": loss.item(),
            **metrics
        }

        rows.append(row)

        for key in totals:
            totals[key] += metrics[key]

        # Сохраняем маску: 0 — фон, 255 — морщины
        mask_image = (
            prediction.astype(np.uint8) * 255
        )

        Image.fromarray(mask_image).save(
            prediction_dir / f"{image_id}_mask.png"
        )

        if (index + 1) % 10 == 0:
            print(
                f"Обработано: "
                f"{index + 1}/{len(dataset)}",
                flush=True
            )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    # Macro — среднее по отдельным изображениям
    macro = {
        name: float(np.mean([
            row[name] for row in rows
        ]))
        for name in METRIC_NAMES
    }

    # Micro — метрики по суммарному числу пикселей
    micro = metrics_from_counts(
        totals["TP"],
        totals["FP"],
        totals["FN"],
        totals["TN"]
    )

    summary = {
        "Model": model_key,
        "Epoch": epoch,
        "Images": len(dataset),
        "Val_Loss": total_loss / len(dataset),

        **{
            f"Macro_{name}": macro[name]
            for name in METRIC_NAMES
        },

        **{
            f"Micro_{name}": micro[name]
            for name in METRIC_NAMES
        },

        "Seconds": elapsed,
        "Peak_memory_GiB": peak_memory
    }

    print("\nMACRO:")

    for name in METRIC_NAMES:
        print(f"{name}: {macro[name]:.6f}")

    print("\nMICRO:")

    for name in METRIC_NAMES:
        print(f"{name}: {micro[name]:.6f}")

    print(
        f"\nValidation Loss: "
        f"{summary['Val_Loss']:.6f}"
    )

    print(f"Время: {elapsed:.2f} сек.")
    print(f"Пиковая память: {peak_memory:.2f} GiB")

    # Освобождаем видеопамять перед следующей моделью
    del model
    del inputs
    del targets
    del logits
    del loss

    torch.cuda.empty_cache()

    return rows, summary


# ==========================================================
# 6. ЦВЕТНАЯ КАРТА ОШИБОК
# ==========================================================

def create_error_overlay(rgb, prediction, target):

    overlay = rgb.copy()

    tp = prediction & target
    fp = prediction & ~target
    fn = ~prediction & target

    # Зелёный — правильно выделенные морщины
    overlay[tp] = [0, 255, 0]

    # Красный — ложные срабатывания
    overlay[fp] = [255, 0, 0]

    # Синий — пропущенные морщины
    overlay[fn] = [0, 0, 255]

    return overlay


# ==========================================================
# 7. СОЗДАНИЕ ВИЗУАЛИЗАЦИИ
# ==========================================================

def visualize_examples(dataset, all_rows):

    examples_dir = OUTPUT_DIR / "individual_examples"

    examples_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Выбираем 6 изображений случайно, но воспроизводимо.
    # Выбор не зависит от качества предсказаний.
    rng = np.random.default_rng(SEED)

    indices = sorted(
        rng.choice(
            len(dataset),
            size=min(NUM_EXAMPLES, len(dataset)),
            replace=False
        ).tolist()
    )

    metrics_lookup = {
        (row["Model"], row["ID"]): row
        for row in all_rows
    }

    fig, axes = plt.subplots(
        len(indices),
        10,
        figsize=(30, 3.3 * len(indices)),
        squeeze=False
    )

    for row_index, index in enumerate(indices):

        image_id = dataset.ids[index]

        inputs, target_tensor = dataset[index]

        target = target_tensor.numpy().astype(bool)

        # Восстанавливаем RGB из диапазона [-1, 1]
        masked_rgb = (
            inputs[:3]
            .permute(1, 2, 0)
            .numpy()
        )

        masked_rgb = np.clip(
            np.rint((masked_rgb + 1.0) * 127.5),
            0,
            255
        ).astype(np.uint8)

        texture = np.clip(
            np.rint(
                (inputs[3].numpy() + 1.0) * 127.5
            ),
            0,
            255
        ).astype(np.uint8)

        # Загружаем исходное фото без маскирования
        with Image.open(
            ORIGINAL_RGB_DIR / f"{image_id}.png"
        ) as image:

            original_rgb = np.array(
                image.convert("RGB").resize(
                    (IMG_SIZE, IMG_SIZE),
                    Image.Resampling.BILINEAR
                )
            )

        panels = [
            (original_rgb, f"Original: {image_id}", None),
            (masked_rgb, "Masked RGB", None),
            (texture, "Texture Map", "gray"),
            (target, "Ground Truth", "gray")
        ]

        predictions = {}
        overlays = {}

        for model_key, config in MODELS.items():

            prediction_path = (
                OUTPUT_DIR
                / f"predictions_{model_key}"
                / f"{image_id}_mask.png"
            )

            with Image.open(prediction_path) as image:

                prediction = (
                    np.array(image.convert("L")) > 127
                )

            predictions[model_key] = prediction

            overlays[model_key] = create_error_overlay(
                original_rgb,
                prediction,
                target
            )

            metrics = metrics_lookup[
                (model_key, image_id)
            ]

            title = (
                f"{config['name']}\n"
                f"IoU: {metrics['IoU']:.4f}\n"
                f"Dice: {metrics['Dice']:.4f}"
            )

            panels.append(
                (prediction, title, "gray")
            )

            # Сохраняем отдельные карты ошибок
            Image.fromarray(
                overlays[model_key]
            ).save(
                examples_dir
                / f"{image_id}_{model_key}_errors.png"
            )

        for model_key, config in MODELS.items():

            panels.append((
                overlays[model_key],
                f"Errors: {config['name']}",
                None
            ))

        # Общая сравнительная таблица
        for column, (image, title, cmap) in enumerate(panels):

            ax = axes[row_index, column]

            if cmap == "gray":

                vmax = (
                    1 if image.dtype == bool else 255
                )

                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=vmax,
                    interpolation="nearest"
                )

            else:
                ax.imshow(
                    image,
                    interpolation="nearest"
                )

            ax.set_title(title, fontsize=11)
            ax.axis("off")

        # Отдельная визуализация для каждого лица
        individual_fig, individual_axes = plt.subplots(
            2,
            5,
            figsize=(20, 9)
        )

        for ax, (image, title, cmap) in zip(
            individual_axes.flat,
            panels
        ):

            if cmap == "gray":

                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=1 if image.dtype == bool else 255,
                    interpolation="nearest"
                )

            else:
                ax.imshow(
                    image,
                    interpolation="nearest"
                )

            ax.set_title(title)
            ax.axis("off")

        individual_fig.suptitle(
            "Green: TP | Red: FP | Blue: FN"
        )

        individual_fig.tight_layout()

        individual_fig.savefig(
            examples_dir / f"{image_id}_comparison.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(individual_fig)

        print(f"Визуализация сохранена: {image_id}")

    fig.suptitle(
        "Validation comparison | "
        "Green: TP | Red: FP | Blue: FN",
        fontsize=18
    )

    fig.tight_layout(rect=(0, 0, 1, 0.97))

    fig.savefig(
        OUTPUT_DIR / "qualitative_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Сохраняем ID выбранных фотографий
    (OUTPUT_DIR / "example_ids.txt").write_text(
        "\n".join(
            dataset.ids[index] for index in indices
        ) + "\n",
        encoding="utf-8"
    )


# ==========================================================
# 8. СОХРАНЕНИЕ CSV
# ==========================================================

def save_csv(path, rows):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================================
# 9. ОСНОВНАЯ ПРОГРАММА
# ==========================================================

def main():

    set_seed(SEED)

    if DEVICE.type != "cuda":
        raise RuntimeError("CUDA недоступна")

    print("=" * 60)
    print("U-NET COMPARISON — VALIDATION")
    print("=" * 60)

    print("Устройство:", DEVICE)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Разрешение:", IMG_SIZE)

    # Проверяем наличие всех трёх моделей
    for config in MODELS.values():

        if not config["path"].is_file():
            raise FileNotFoundError(config["path"])

    # Загружаем только Validation
    val_ids = read_ids(
        find_split("manual_val.txt")
    )

    train_ids = read_ids(
        find_split("manual_train.txt")
    )

    test_ids = read_ids(
        find_split("manual_test.txt")
    )

    assert len(val_ids) == 100
    assert not set(val_ids) & set(train_ids)
    assert not set(val_ids) & set(test_ids)

    dataset = FineTuneDataset(
        val_ids,
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    print("Validation:", len(dataset))
    print("Test не используется")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_rows = []
    summaries = []

    # Последовательно оцениваем три модели
    for model_key, config in MODELS.items():

        rows, summary = evaluate_model(
            model_key,
            config,
            dataset,
            loader
        )

        all_rows.extend(rows)
        summaries.append(summary)

    # Сохраняем результаты
    save_csv(
        OUTPUT_DIR / "per_image_metrics.csv",
        all_rows
    )

    save_csv(
        OUTPUT_DIR / "comparison_metrics.csv",
        summaries
    )

    # Формируем текстовый отчёт
    lines = [
        "U-NET COMPARISON — VALIDATION",
        "Images: 100",
        "Resolution: 1024 x 1024",
        "Input: Masked RGB + Texture",
        "Prediction: argmax",
        ""
    ]

    for summary in summaries:

        lines.append("=" * 50)

        lines.append(
            MODELS[summary["Model"]]["name"]
        )

        lines.append(
            f"Checkpoint epoch: {summary['Epoch']}"
        )

        lines.append(
            f"Validation Loss: {summary['Val_Loss']:.6f}"
        )

        for aggregation in ["Macro", "Micro"]:

            lines.append(f"\n{aggregation.upper()}:")

            for name in METRIC_NAMES:

                value = summary[
                    f"{aggregation}_{name}"
                ]

                lines.append(
                    f"{name}: {value:.6f}"
                )

        lines.append("")

    report = "\n".join(lines)

    (OUTPUT_DIR / "summary.txt").write_text(
        report,
        encoding="utf-8"
    )

    # Создаём сравнительные изображения
    visualize_examples(dataset, all_rows)

    print("\n" + report)

    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ ЗАВЕРШЕНО")
    print("=" * 60)

    print("Результаты:", OUTPUT_DIR)

    print(
        "Визуализация:",
        OUTPUT_DIR / "qualitative_comparison.png"
    )


if __name__ == "__main__":
    main()
