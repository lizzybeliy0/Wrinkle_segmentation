# diagnose_unet_nan.py just test that i can study my CNN on my GTX 1660 Ti
from pathlib import Path
import sys
import gc

import torch
import torch.nn.functional as F

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from unet.unet_model import UNet
from datasets.ffhq_dataset import (
    WeakWrinkleDataset,
    ManualWrinkleDataset
)

DATA_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset"
)

SPLITS_DIR = PROJECT_DIR / "splits"

DEVICE = torch.device("cuda")


def inspect_tensor(name, tensor):

    finite = torch.isfinite(tensor)

    nan_count = torch.isnan(tensor).sum().item()
    inf_count = torch.isinf(tensor).sum().item()

    print(f"\n{name}")
    print("Shape:", tuple(tensor.shape))
    print("Dtype:", tensor.dtype)
    print("Все значения конечны:", finite.all().item())
    print("NaN:", nan_count)
    print("Inf:", inf_count)

    if finite.any():
        values = tensor[finite]
        print("Min:", values.min().item())
        print("Max:", values.max().item())


def test_precision(name, x, target, in_channels,
                   out_channels, task, use_amp):

    precision_name = "FP16 AMP" if use_amp else "FP32"

    print("\n" + "=" * 50)
    print(name, precision_name)
    print("=" * 50)

    model = None

    try:
        # Одинаковая начальная инициализация
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        model = UNet(
            n_channels=in_channels,
            n_classes=out_channels,
            bilinear=True
        ).to(DEVICE)

        model.train()

        x = x.unsqueeze(0).to(DEVICE)
        target = target.unsqueeze(0).to(DEVICE)

        inspect_tensor("Вход", x)
        inspect_tensor("Целевая разметка", target)

        torch.cuda.reset_peak_memory_stats()

        with torch.no_grad():

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):

                prediction = model(x)

            inspect_tensor("Предсказание U-Net", prediction)

            # Loss считаем в FP32
            prediction_fp32 = prediction.float()

            if task == "pretraining":

                loss = F.mse_loss(
                    prediction_fp32,
                    target.float()
                )

            else:

                loss = F.cross_entropy(
                    prediction_fp32,
                    target.long()
                )

            inspect_tensor("Loss", loss)

            print(
                "\nLoss конечный:",
                torch.isfinite(loss).item()
            )

        print(
            "Пиковая видеопамять:",
            round(
                torch.cuda.max_memory_allocated() / 1024**3,
                2
            ),
            "GB"
        )

    except torch.cuda.OutOfMemoryError:
        print("\nНедостаточно видеопамяти для этого режима.")

    except Exception as error:
        print("\nОшибка:", repr(error))

    finally:
        model = None
        gc.collect()
        torch.cuda.empty_cache()


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA не обнаружена!")

    print("GPU:", torch.cuda.get_device_name(0))

    # Первый этап
    weak_dataset = WeakWrinkleDataset(
        images_dir=r"F:\diplom\datasets\ffhq-dataset\images1024x1024",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        split_file=SPLITS_DIR / "weak_train.txt",
        image_size=None
    )

    weak_image, weak_texture, weak_id = weak_dataset[0]

    print("\nWeak image ID:", weak_id)

    test_precision(
        "PRETRAINING",
        weak_image,
        weak_texture,
        3,
        1,
        "pretraining",
        use_amp=False
    )

    test_precision(
        "PRETRAINING",
        weak_image,
        weak_texture,
        3,
        1,
        "pretraining",
        use_amp=True
    )

    del weak_dataset, weak_image, weak_texture
    gc.collect()
    torch.cuda.empty_cache()

    # Второй этап
    manual_dataset = ManualWrinkleDataset(
        masked_images_dir=DATA_DIR / "masked_face_images",
        weak_masks_dir=DATA_DIR / "data" / "weak_wrinkle_masks",
        manual_masks_dir=DATA_DIR / "data" / "manual_wrinkle_masks",
        split_file=SPLITS_DIR / "manual_train.txt",
        image_size=None
    )

    manual_input, manual_mask, manual_id = manual_dataset[0]

    print("\nManual image ID:", manual_id)

    test_precision(
        "FINE-TUNING",
        manual_input,
        manual_mask,
        4,
        2,
        "finetuning",
        use_amp=False
    )

    test_precision(
        "FINE-TUNING",
        manual_input,
        manual_mask,
        4,
        2,
        "finetuning",
        use_amp=True
    )

    print("\nДиагностика завершена.")


if __name__ == "__main__":
    main()