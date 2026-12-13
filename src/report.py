"""Таблицы и пояснения, формируемые по фактическим результатам."""

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import ConfusionMatrixDisplay

from .data import load
from .experiment import MAIN, BASE, BEST


def diagnostic(task, predictions):
    y = load(task, "test").y
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

    for ax, (source, pred) in zip(axes, predictions.items()):
        if task == "phishing":
            ConfusionMatrixDisplay.from_predictions(
                y,
                pred > 0.5,
                ax=ax,
                cmap="Blues",
                colorbar=False,
                display_labels=["Обычный", "Фишинг"],
            )
            ax.set(xlabel="Прогноз", ylabel="Истинный класс")
        else:
            ax.hexbin(y, pred, gridsize=30, mincnt=1, bins="log", cmap="viridis")
            ax.plot([0, 10], [0, 10], "--", color="darkred")
            ax.set(xlabel="CVSS v3", ylabel="Прогноз")

        ax.set_title(source)
    plt.show()


def compare(task, table):
    metric = MAIN[task]
    pivot = table.pivot(index="implementation", columns="mode", values=metric)

    for name in ["sklearn", "Своя"]:
        a, b = pivot.loc[name, [BASE, BEST]]
        gain = (b - a) if task == "phishing" else (a - b)
        verdict = (
            "лучше" if gain > 1e-6 else "хуже" if gain < -1e-6 else "без изменения"
        )
        print(
            f"{name}. {metric} до подбора {a:.5f}, после {b:.5f}. На тесте {verdict}."
        )

    for mode in [BASE, BEST]:
        delta = pivot.loc["Своя", mode] - pivot.loc["sklearn", mode]
        print(f"{mode}. Разность {metric} (своя минус sklearn) {delta:+.5f}.")

    for row in table[table["mode"] == BEST].itertuples():
        if task == "phishing":
            missed = round((1 - row.Recall) * load(task, "test").y.sum())
            print(f"{row.implementation} пропускает {missed} фишинговых сайтов.")
        else:
            print(
                f"{row.implementation} ошибается максимум на один балл в {row.Within1:.1%} случаев."
            )


def ranking(task, table):
    metric = MAIN[task]
    selected = table[table["mode"] == BEST]

    pivot = selected.pivot(index="algorithm", columns="implementation", values=metric)
    pivot = pivot.sort_values("sklearn", ascending=task == "cvss")

    ax = pivot.plot.barh(figsize=(9, 4), color=["#126782", "#e39244"])
    ax.invert_yaxis()
    ax.set(
        xlabel=metric, ylabel="", title="Результаты после подбора на кросс-валидации"
    )
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.07), ncol=2)

    plt.tight_layout()
    plt.show()

    for col in pivot:
        best = pivot[col].max() if task == "phishing" else pivot[col].min()
        names = ", ".join(pivot.index[np.isclose(pivot[col], best, atol=1e-9, rtol=0)])
        print(f"{col}. Лучший результат у модели «{names}», {metric} = {best:.5f}.")
    return pivot
