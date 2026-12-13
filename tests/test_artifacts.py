"""Проверки готового отчёта. Разбиения проверяем при наличии локальных данных."""

import unittest

import nbformat
import numpy as np
import pandas as pd

from src.data import ROOT, OUT, PAGE, URL, load
from src.experiment import BASE, BEST, NAMES, TASKS, results


class ReportTests(unittest.TestCase):
    def test_notebooks(self):
        paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(paths), 7)

        for path in paths:
            with self.subTest(path=path):
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                self.assertTrue(
                    any(
                        cell.id.startswith("scale-") and cell.get("outputs")
                        for cell in notebook.cells
                    ),
                    f"Отсутствуют результаты расширенного эксперимента в {path.name}",
                )

                for i, cell in enumerate(notebook.cells):
                    if cell.cell_type != "code":
                        continue
                    self.assertGreater(i, 0)

                    self.assertEqual(notebook.cells[i - 1].cell_type, "markdown")
                    self.assertTrue(notebook.cells[i - 1].source.strip())

                    self.assertIsNotNone(cell.execution_count)
                    self.assertFalse(
                        any(o.output_type == "error" for o in cell.outputs)
                    )

    def test_scores(self):
        for task in TASKS:
            table = results(task)
            self.assertEqual(set(table.algorithm), set(NAMES))
            self.assertEqual(len(table), 20)

            self.assertTrue(np.isfinite(table.select_dtypes("number")).all().all())
            self.assertFalse(
                table.duplicated(["algorithm", "implementation", "mode"]).any()
            )

            self.assertEqual(set(table["mode"]), {BASE, BEST})
            self.assertEqual(set(table.implementation), {"sklearn", "Своя"})

            if task == "phishing":
                self.assertTrue(table.F1.between(0, 1).all())
                self.assertTrue(table.AUC.between(0, 1).all())
            else:
                self.assertTrue((table.RMSE >= table.MAE).all())
                self.assertTrue(table.Within1.between(0, 1).all())

    def test_scale_report(self):
        folder = ROOT / "results"
        report = pd.read_csv(folder / "benchmark_80000.csv")
        labs = pd.concat(
            [pd.read_csv(folder / f"{lab}_80k.csv") for lab in range(1, 6)],
            ignore_index=True,
        )
        pd.testing.assert_frame_equal(report, labs)

        self.assertEqual(len(report), 40)
        self.assertTrue(report.test.eq(16000).all())
        self.assertTrue((report[["prep_s", "fit_s", "predict_s"]] >= 0).all().all())

        for task in TASKS:
            baseline = results(task)
            settings = baseline[baseline["mode"] == BEST].set_index(
                ["algorithm", "implementation"]
            )[["extra", "tune"]]

            for size in (12000, 64000):
                group = report[(report.task == task) & (report.train == size)]
                measured = group.set_index(["algorithm", "implementation"])
                pd.testing.assert_frame_equal(measured[settings.columns], settings)

                if task == "phishing":
                    # Ловим вырождение логистической модели в постоянный ответ.
                    self.assertTrue(group.F1.between(0, 1, inclusive="right").all())
                else:
                    self.assertTrue((group.RMSE >= group.MAE).all())

    @unittest.skipUnless(
        (OUT / "cvss_train_80k.csv").exists(), "Сначала выполните python -m src.data"
    )
    def test_scale_splits(self):
        for task in TASKS:
            small, old_test = load(task), load(task, "test")
            large, holdout = load(task, "train_80k"), load(task, "test_80k")
            self.assertEqual((len(large), len(holdout)), (64000, 16000))
            keys = URL + PAGE if task == "phishing" else ["text"]
            combined = pd.concat([large, holdout, old_test])
            self.assertFalse(combined.duplicated(keys).any())
            self.assertEqual(len(large.merge(small)), len(small))

    @unittest.skipUnless(
        (OUT / "cvss_train.csv").exists(), "Сначала выполните python -m src.data"
    )
    def test_splits(self):
        for task in TASKS:
            train, test = load(task), load(task, "test")
            self.assertEqual((len(train), len(test)), (12000, 3000))

            data = pd.concat([train, test])
            self.assertFalse(data.isna().any().any())

            if task == "phishing":
                self.assertEqual(set(data.columns), set(URL + PAGE + ["y"]))
                self.assertFalse(data.duplicated(URL + PAGE).any())
                self.assertEqual(set(data.y), {0, 1})
            else:
                self.assertEqual(set(data.columns), {"text", "cwe", "y"})
                self.assertTrue(data.y.between(0, 10).all())
                self.assertFalse(data.text.duplicated().any())
