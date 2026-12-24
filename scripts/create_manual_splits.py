# create_manual_splits.py create splits 80/10/10
from pathlib import Path
import random


# Папка проекта
PROJECT_DIR = Path(r"F:\CNNs\CNN1")

# Папка датасета
DATA_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset"
)

MANUAL_DIR = DATA_DIR / "data" / "manual_wrinkle_masks"

# Список тестовых ID авторов
TEST_FILE = PROJECT_DIR / "test_file_lists.txt"

# Папка для файлов разделения
OUTPUT_DIR = PROJECT_DIR / "splits"


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Получаем все ID ручных масок
    manual_ids = sorted(
        path.stem for path in MANUAL_DIR.glob("*.png")
    )

    # Загружаем тестовые ID
    test_ids = [
        line.strip()
        for line in TEST_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Проверяем исходные данные
    if len(manual_ids) != 1000:
        raise ValueError(f"Ожидалось 1000 масок, найдено {len(manual_ids)}")

    if len(test_ids) != 100:
        raise ValueError(f"Ожидалось 100 тестовых ID, найдено {len(test_ids)}")

    if len(set(test_ids)) != len(test_ids):
        raise ValueError("В тестовом списке есть дубликаты")

    if not set(test_ids).issubset(set(manual_ids)):
        raise ValueError("Некоторые тестовые ID отсутствуют среди ручных масок")

    # Отделяем тестовые изображения
    remaining_ids = [
        image_id for image_id in manual_ids
        if image_id not in set(test_ids)
    ]

    # Фиксированная случайная выборка для повторяемости
    rng = random.Random(42)

    val_ids = sorted(rng.sample(remaining_ids, 100))

    val_set = set(val_ids)

    # Оставшиеся 800 изображений идут в обучение
    train_ids = sorted(
        image_id for image_id in remaining_ids
        if image_id not in val_set
    )

    # Сохраняем файлы
    splits = {
        "manual_train.txt": train_ids,
        "manual_val.txt": val_ids,
        "manual_test.txt": test_ids,
    }

    for filename, ids in splits.items():

        output_path = OUTPUT_DIR / filename

        output_path.write_text(
            "\n".join(ids) + "\n",
            encoding="utf-8"
        )

        print(f"{filename}: {len(ids)} изображений")

    print("\nРазделение успешно создано!")

    print("Всего:", len(train_ids) + len(val_ids) + len(test_ids))

    print("Seed: 42")


if __name__ == "__main__":
    main()