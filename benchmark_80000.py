"""Замеры с общим тестом на 16 000 строк для лабораторных 1–5."""

from time import perf_counter

import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import ROOT, load
from src.experiment import MAIN, NAMES, TASKS, build, features, predict, scores

RESULTS = ROOT / "results"


@threadpool_limits.wrap(limits=1)
def measure(lab, configs):
    """Фиксируем настройки, переобучаем преобразования для каждого размера."""
    rows = []
    for task in TASKS:
        extra, tune = configs[task]
        test = load(task, "test_80k")
        for part in ("train", "train_80k"):
            train = load(task, part)
            y = train.y.to_numpy()
            start = perf_counter()
            x, v = features(train, test, task, extra)
            prep_s = perf_counter() - start
            for own in (False, True):
                model = build(lab, task, tune, own)
                start = perf_counter()
                model.fit(x, y)
                fitted = perf_counter()
                pred = predict(model, v, task, own)
                predicted = perf_counter()
                rows.append(
                    dict(
                        task=task,
                        train=len(train),
                        test=len(test),
                        algorithm=NAMES[lab - 1],
                        implementation="Своя" if own else "sklearn",
                        extra=extra,
                        tune=tune,
                        prep_s=prep_s,
                        fit_s=fitted - start,
                        predict_s=predicted - fitted,
                        **scores(task, test.y, pred),
                    )
                )

    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"{lab}_80k.csv", index=False)
    return table


def collect():
    table = pd.concat(
        [pd.read_csv(RESULTS / f"{lab}_80k.csv") for lab in range(1, 6)],
        ignore_index=True,
    )
    keys = ["task", "algorithm", "implementation", "train"]
    expected = pd.MultiIndex.from_product(
        [TASKS, NAMES, ["sklearn", "Своя"], [12000, 64000]]
    )

    if (
        len(table) != len(expected)
        or not expected.isin(table.set_index(keys).index).all()
    ):
        raise ValueError("Проверьте полноту замеров лабораторных 1–5")

    if not table.test.eq(16000).all():
        raise ValueError("Размер общего теста должен быть равен 16 000")
    table.to_csv(RESULTS / "benchmark_80000.csv", index=False)
    return table


def comparison(table, task):
    metric = MAIN[task]
    frame = table[table.task == task].set_index(["algorithm", "implementation"])
    small = frame[frame.train == 12000]
    large = frame[frame.train == 64000]
    summary = pd.DataFrame(
        {
            f"{metric} 12 тыс.": small[metric],
            f"{metric} 64 тыс.": large[metric],
            "Δ метрики": large[metric] - small[metric],
            "Время 12 тыс., с": small.fit_s + small.predict_s,
            "Время 64 тыс., с": large.fit_s + large.predict_s,
        }
    )
    summary["Рост времени, раз"] = (
        summary["Время 64 тыс., с"] / summary["Время 12 тыс., с"]
    )
    return summary.rename_axis(["Алгоритм", "Реализация"])
