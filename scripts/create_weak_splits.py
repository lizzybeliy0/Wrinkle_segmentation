# create_weak_splits.py create splits 80/10/10 withot manual_splits
from pathlib import Path
import random


# Пути к данным
PROJECT_DIR = Path(r"F:\CNNs\CNN1")

DATA_DIR = Path(
    r"F:\diplom\datasets\ffhq-wrinkle-dataset"
)

WEAK_DIR = DATA_DIR / "data" / "weak_wrinkle_masks"
SPLITS_DIR = PROJECT_DIR / "splits"

SEED = 42


def read_ids(path):
    """Читает список идентификаторов из txt."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_ids(path, ids):
    """Сохраняет список идентификаторов в txt."""
    path.write_text(
        "\n".join(sorted(ids)) + "\n",
        encoding="utf-8"
    )


def main():

    # Читаем уже созданные ручные выборки
    manual_train = read_ids(SPLITS_DIR / "manual_train.txt")
    manual_val = read_ids(SPLITS_DIR / "manual_val.txt")
    manual_test = read_ids(SPLITS_DIR / "manual_test.txt")

    # Проверяем ручные выборки
    assert len(manual_train) == 800
    assert len(manual_val) == 100
    assert len(manual_test) == 100

    # Получаем ID всех слабых карт
    weak_paths = list(WEAK_DIR.rglob("*.png"))
    weak_ids = [path.stem for path in weak_paths]

    if len(weak_ids) != 50000:
        raise ValueError(
            f"Ожидалось 50000 слабых карт, найдено {len(weak_ids)}"
        )

    if len(set(weak_ids)) != 50000:
        raise ValueError("Найдены повторяющиеся ID слабых карт")

    weak_set = set(weak_ids)

    # Проверяем, что все ручные изображения есть в слабом наборе
    manual_all = set(manual_train + manual_val + manual_test)

    if not manual_all.issubset(weak_set):
        raise ValueError(
            "Некоторые ручные изображения отсутствуют в слабом наборе"
        )

    # Исключаем ручную validation и test выборки
    excluded = set(manual_val) | set(manual_test)

    eligible_ids = weak_set - excluded

    if len(eligible_ids) != 49800:
        raise ValueError(
            f"Ожидалось 49800 доступных ID, найдено {len(eligible_ids)}"
        )

    # 80/10/10 от 49800
    train_count = 39840
    val_count = 4980
    test_count = 4980

    # Все 800 ручных train-изображений включаем в weak train
    rng = random.Random(SEED)

    remaining_ids = sorted(eligible_ids - set(manual_train))
    rng.shuffle(remaining_ids)

    additional_train = remaining_ids[:train_count - len(manual_train)]

    weak_train = set(manual_train) | set(additional_train)

    remaining_ids = remaining_ids[len(additional_train):]

    # Оставшиеся данные делим на validation и test
    weak_val = set(remaining_ids[:val_count])
    weak_test = set(remaining_ids[val_count:])

    # Контроль размеров
    assert len(weak_train) == train_count
    assert len(weak_val) == val_count
    assert len(weak_test) == test_count

    # Контроль отсутствия пересечений
    assert weak_train.isdisjoint(weak_val)
    assert weak_train.isdisjoint(weak_test)
    assert weak_val.isdisjoint(weak_test)

    # Validation и test ручной выборки не попадают в pretraining
    assert weak_train.isdisjoint(set(manual_val))
    assert weak_train.isdisjoint(set(manual_test))
    assert weak_val.isdisjoint(manual_all)
    assert weak_test.isdisjoint(manual_all)

    # Сохраняем списки
    save_ids(SPLITS_DIR / "weak_train.txt", weak_train)
    save_ids(SPLITS_DIR / "weak_val.txt", weak_val)
    save_ids(SPLITS_DIR / "weak_test.txt", weak_test)

    print("Разделение слабых данных успешно создано!")
    print("Weak train:", len(weak_train))
    print("Weak validation:", len(weak_val))
    print("Weak test:", len(weak_test))

    print("\nПроверки разделения:")

    manual_holdout = set(manual_val) | set(manual_test)

    weak_all = weak_train | weak_val | weak_test

    print(
        "Все 800 manual train входят в weak train:",
        set(manual_train).issubset(weak_train)
    )

    print(
        "Manual validation и test исключены из weak-выборок:",
        manual_holdout.isdisjoint(weak_all)
    )

    print(
        "Manual train отсутствуют в weak validation/test:",
        set(manual_train).isdisjoint(weak_val | weak_test)
    )

    print(
        "Weak-выборки не пересекаются:",
        weak_train.isdisjoint(weak_val)
        and weak_train.isdisjoint(weak_test)
        and weak_val.isdisjoint(weak_test)
    )

    print("\nSeed:", SEED)

if __name__ == "__main__":
    main()