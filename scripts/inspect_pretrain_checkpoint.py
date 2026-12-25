# inspect_pretrain_checkpoint.py watch results of examples 4 from 128 of pretraining
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from unet.unet_model import UNet
from datasets.ffhq_dataset import WeakWrinkleDataset


DATA_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset"
)

SPLITS_DIR = PROJECT_DIR / "splits"

CHECKPOINT = (
    PROJECT_DIR
    / "checkpoints"
    / "pretraining_unet_pilot"
    / "best_val.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():

    # Создаём validation Dataset
    dataset = WeakWrinkleDataset(
        images_dir=r"F:\diplom\datasets\ffhq-dataset\images1024x1024",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        split_file=SPLITS_DIR / "weak_val.txt",
        image_size=None
    )

    # Повторяем выбор тех же 32 примеров,
    # которые использовались в пилотном обучении
    generator = torch.Generator().manual_seed(43)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:32].tolist()

    # Загружаем U-Net
    model = UNet(
        n_channels=3,
        n_classes=1,
        bilinear=True
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint:", CHECKPOINT)
    print("Epoch:", checkpoint["epoch"])
    print("Global step:", checkpoint["global_step"])
    print("Best validation loss:", checkpoint["best_val_loss"])

    total_model_loss = 0.0
    total_baseline_loss = 0.0

    examples = []

    with torch.inference_mode():

        for i, index in enumerate(indices):

            image, texture, image_id = dataset[index]

            x = image.unsqueeze(0).to(DEVICE)

            prediction = model(x)[0].cpu()

            # Ошибка модели
            model_loss = F.mse_loss(
                prediction,
                texture
            ).item()

            # Простейший baseline:
            # вместо предсказания всегда выдаём чёрную карту.
            black_prediction = torch.full_like(
                texture,
                -1.0
            )

            baseline_loss = F.mse_loss(
                black_prediction,
                texture
            ).item()

            total_model_loss += model_loss
            total_baseline_loss += baseline_loss

            if i < 4:

                examples.append((
                    image,
                    texture,
                    prediction,
                    image_id
                ))

    model_loss = total_model_loss / len(indices)

    baseline_loss = total_baseline_loss / len(indices)

    print("\nРЕЗУЛЬТАТЫ НА VALIDATION")

    print(f"U-Net MSE: {model_loss:.6f}")
    print(f"Black baseline MSE: {baseline_loss:.6f}")

    if baseline_loss > 0:
        improvement = (
            1 - model_loss / baseline_loss
        ) * 100

        print(f"Улучшение относительно baseline: {improvement:.2f}%")

    print("\nПоказываем 4 примера...")

    fig, axes = plt.subplots(
        4, 4,
        figsize=(16, 16)
    )

    for i, (image, target, prediction, image_id) in enumerate(examples):

        # RGB в диапазон 0...255
        rgb = (
            image.permute(1, 2, 0).numpy() + 1
        ) * 127.5

        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        # Возвращаем текстурные карты к 0...255
        target_image = (
            (target[0].numpy() + 1) * 127.5
        )

        prediction_image = (
            (prediction[0].numpy() + 1) * 127.5
        )

        prediction_image = np.clip(
            prediction_image, 0, 255
        )

        # Абсолютная ошибка в шкале яркости
        error_image = np.abs(
            prediction_image - target_image
        )

        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title(f"RGB: {image_id}")

        axes[i, 1].imshow(
            target_image,
            cmap="gray",
            vmin=0,
            vmax=255
        )
        axes[i, 1].set_title("True Texture")

        axes[i, 2].imshow(
            prediction_image,
            cmap="gray",
            vmin=0,
            vmax=255
        )
        axes[i, 2].set_title("Predicted Texture")

        axes[i, 3].imshow(
            error_image,
            cmap="inferno",
            vmin=0,
            vmax=50
        )
        axes[i, 3].set_title("Absolute Error")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()