import unittest
import numpy as np

from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.experiment import build, scores
from src.models import Neighbors, Linear, Tree


class ModelTests(unittest.TestCase):
    def test_duplicates(self):
        x = np.array([[0.0], [0.0], [2.0]])
        model = Neighbors(3, "distance").fit(x, np.array([0.0, 1.0, 1.0]))
        self.assertAlmostEqual(model.predict(x[:1])[0], 0.5)

    def test_linear_intercept(self):
        x = np.arange(10.0).reshape(-1, 1)
        np.testing.assert_allclose(
            Linear(False).fit(x, 2 * x[:, 0] + 3).predict(x), 2 * x[:, 0] + 3
        )

    def test_tree(self):
        x = np.arange(8.0).reshape(-1, 1)
        y = (x[:, 0] > 4).astype(float)
        np.testing.assert_allclose(
            Tree(max_depth=1, min_samples_leaf=1).fit(x, y).predict(x), y
        )
        np.testing.assert_allclose(Tree().fit(x, y).predict(x), y.mean())

    def test_all(self):
        for task in ("phishing", "cvss"):
            generator = make_classification if task == "phishing" else make_regression
            x, y = generator(
                n_samples=500, n_features=6, n_informative=4, random_state=11
            )
            x, v, y, t = train_test_split(x, y, random_state=11)
            scale = StandardScaler().fit(x)
            x, v = scale.transform(x), scale.transform(v)

            for lab in range(1, 6):
                for tune in (False, True):
                    with self.subTest(task=task, lab=lab, tune=tune):
                        pred = build(lab, task, tune, True).fit(x, y).predict(v)
                        self.assertEqual(pred.shape, t.shape)
                        self.assertTrue(np.isfinite(pred).all())

                        if task == "phishing":
                            self.assertTrue(((0 <= pred) & (pred <= 1)).all())
                            self.assertGreater(scores(task, t, pred)["AUC"], 0.6)
                        else:
                            self.assertGreater(scores(task, t, pred)["R2"], 0)
