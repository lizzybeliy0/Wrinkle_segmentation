# verify_splits.py check intersection manual_splits and weak_splits
from pathlib import Path

PROJECT = Path(r"F:\CNNs\CNN1")
DATA = Path(r"F:\diplom\datasets\ffhq-wrinkle-dataset")
SPLITS = PROJECT / "splits"


def read_ids(filename):
    path = SPLITS / filename
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def check(condition, message):
    if not condition:
        raise AssertionError("ОШИБКА: " + message)
    print("[OK]", message)


# Ручные выборки
mt = read_ids("manual_train.txt")
mv = read_ids("manual_val.txt")
mtest = read_ids("manual_test.txt")

# Слабые выборки
wt = read_ids("weak_train.txt")
wv = read_ids("weak_val.txt")
wtest = read_ids("weak_test.txt")

manual_ids = {
    p.stem for p in (DATA / "data" / "manual_wrinkle_masks").glob("*.png")
}

weak_ids_list = list(
    (DATA / "data" / "weak_wrinkle_masks").rglob("*.png")
)
weak_ids = {p.stem for p in weak_ids_list}

# Проверяем количество и отсутствие дубликатов
for name, ids, expected in [
    ("Manual train", mt, 800),
    ("Manual val", mv, 100),
    ("Manual test", mtest, 100),
    ("Weak train", wt, 39840),
    ("Weak val", wv, 4980),
    ("Weak test", wtest, 4980),
]:
    check(len(ids) == expected, f"{name}: {expected} ID")
    check(len(ids) == len(set(ids)), f"{name}: нет дубликатов")

# Проверяем ручное разделение
check(len(set(mt) | set(mv) | set(mtest)) == 1000,
      "Ручные выборки содержат 1000 разных ID")

check(
    not ((set(mt) & set(mv)) |
         (set(mt) & set(mtest)) |
         (set(mv) & set(mtest))),
    "Ручные выборки не пересекаются"
)

check(set(mt) | set(mv) | set(mtest) == manual_ids,
      "Все ручные маски распределены")

# Проверяем слабое разделение
check(not (
    (set(wt) & set(wv)) |
    (set(wt) & set(wtest)) |
    (set(wv) & set(wtest))
), "Слабые выборки не пересекаются")

weak_union = set(wt) | set(wv) | set(wtest)
excluded = set(mv) | set(mtest)

check(weak_union == weak_ids - excluded,
      "Все допустимые слабые ID распределены")

check(len(weak_ids) == 50000,
      "Исходных слабых карт ровно 50000")

# Проверяем пересечения между этапами
check(set(mt) == set(mt) & set(wt),
      "Все 800 manual train входят в weak train")

check(not (set(mv) & weak_union),
      "Manual validation не участвует в pretraining")

check(not (set(mtest) & weak_union),
      "Manual test не участвует в pretraining")

check(not ((set(mt) & set(wv)) | (set(mt) & set(wtest))),
      "Manual train не попадает в weak val/test")

# Проверяем итог
print("\nВсе проверки пройдены успешно!")