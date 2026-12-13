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
