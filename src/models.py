"""Собственные алгоритмы. Для бинарной задачи predict возвращает P(y=1)."""

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


class Neighbors:
    """Для 0/1 среднее ответов соседей равно доле голосов за класс 1."""

    def __init__(self, n_neighbors=5, weights="uniform"):
        self.k = n_neighbors
        self.weights = weights

    def fit(self, x, y):
        self.x, self.y = x, y
        self.norm = (x**2).sum(axis=1)
        return self

    def predict(self, x):
        answers = []

        # Блоки ограничивают память для попарных расстояний.
        for start in range(0, len(x), 128):
            block = x[start : start + 128]
            d2 = (
                (block**2).sum(axis=1, keepdims=True) + self.norm - 2 * block @ self.x.T
            )
            idx = np.argpartition(d2, self.k - 1, axis=1)[:, : self.k]
            values = self.y[idx]

            if self.weights == "uniform":
                answers.append(values.mean(axis=1))
            else:
                d = np.sqrt(np.maximum(np.take_along_axis(d2, idx, axis=1), 0))
                exact = d < 1e-6
                weights = np.where(
                    exact.any(axis=1, keepdims=True), exact, 1 / np.maximum(d, 1e-6)
                )
                answers.append(np.average(values, axis=1, weights=weights))

        return np.concatenate(answers)


class Linear:
    """Логистическая регрессия методом Ньютона или МНК с возможным штрафом L2."""

    def __init__(self, binary, C=1.0, alpha=0.0):
        self.binary, self.penalty = binary, 1 / C if binary else alpha

    def fit(self, x, y):
        a = np.column_stack((np.ones(len(x)), x))
        reg = np.eye(a.shape[1]) * self.penalty
        reg[0, 0] = 0  # свободный член не штрафуем

        if not self.binary:
            self.w = np.linalg.lstsq(
                np.vstack([a, np.sqrt(reg)]), np.r_[y, np.zeros(len(reg))], rcond=None
            )[0]
            return self
        self.w = np.zeros(a.shape[1])

        def loss(weights):
            logits = a @ weights
            return (
                np.logaddexp(0, logits).sum()
                - y @ logits
                + 0.5 * weights @ reg @ weights
            )

        current_loss = loss(self.w)
        for _ in range(60):
            p = sigmoid(a @ self.w)
            gradient = a.T @ (p - y) + reg @ self.w
            hessian = (a.T * (p * (1 - p))) @ a + reg
            step = np.linalg.solve(hessian, gradient)

            # На данных с выбросами полный шаг Ньютона может увеличить потери.
            for _ in range(40):
                candidate = self.w - step
                next_loss = loss(candidate)
                if next_loss <= current_loss + 1e-8:
                    self.w = candidate
                    current_loss = next_loss
                    break
                step *= 0.5
            else:
                raise ArithmeticError("Не удалось подобрать шаг Ньютона")

            if np.linalg.norm(step) < 1e-7:
                break

        return self

    def predict(self, x):
        z = x @ self.w[1:] + self.w[0]
        return sigmoid(z) if self.binary else z


class Tree:
    """CART. Для бинарной цели дисперсия равна половине критерия Джини."""

    def __init__(self, max_depth=6, min_samples_leaf=10, random_state=42, subset=False):
        self.depth, self.leaf = max_depth, min_samples_leaf
        self.rng = np.random.default_rng(random_state)
        self.subset = subset

    def fit(self, x, y):
        self.root = self._grow(x, y, self.depth)
        return self

    def _grow(self, x, y, depth):
        n, m = x.shape

        if depth == 0 or n < 2 * self.leaf or np.ptp(y) < 1e-12:
            return y.mean()

        features = (
            self.rng.choice(m, int(np.sqrt(m)), replace=False)
            if self.subset
            else np.arange(m)
        )

        # Сортировка и префиксные суммы дают оценку всех допустимых разбиений.
        values = x[:, features]
        order = np.argsort(values, axis=0)
        sorted_x = np.take_along_axis(values, order, axis=0)
        left = np.cumsum(y[order], axis=0)[:-1]
        size = np.arange(1, n)[:, None]
        gain = (left - size * y.mean()) ** 2 * n / (size * (n - size))
        valid = (
            (sorted_x[:-1] < sorted_x[1:])
            & (size >= self.leaf)
            & (n - size >= self.leaf)
        )
        gain[~valid] = 0
        i, j = np.unravel_index(gain.argmax(), gain.shape)

        if gain[i, j] <= 1e-12:
            return y.mean()
        col = features[j]
        threshold = (float(sorted_x[i, j]) + float(sorted_x[i + 1, j])) / 2
        mask = x[:, col] <= threshold

        return (
            col,
            threshold,
            self._grow(x[mask], y[mask], depth - 1),
            self._grow(x[~mask], y[~mask], depth - 1),
        )

    def predict(self, x):
        out = np.empty(len(x))

        def walk(node, rows):
            if isinstance(node, tuple):
                col, threshold, left, right = node
                mask = x[rows, col] <= threshold
                walk(left, rows[mask])
                walk(right, rows[~mask])
            else:
                out[rows] = node

        walk(self.root, np.arange(len(x)))
        return out


class Forest:
    def __init__(self, n_estimators=20, random_state=42, **params):
        self.n, self.seed, self.params = n_estimators, random_state, params

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        self.trees = []

        for i in range(self.n):
            rows = rng.integers(len(y), size=len(y))
            tree = Tree(**self.params, subset=True, random_state=self.seed + i)
            self.trees.append(tree.fit(x[rows], y[rows]))
        return self

    def predict(self, x):
        return np.mean([tree.predict(x) for tree in self.trees], axis=0)


class Boost:
    """Бустинг первого порядка с логистической или квадратичной потерей."""

    def __init__(self, binary, n_estimators=30, learning_rate=0.1, **params):
        self.binary, self.n, self.rate = binary, n_estimators, learning_rate
        self.params = params

    def fit(self, x, y):
        p = np.clip(y.mean(), 1e-8, 1 - 1e-8)
        self.start = np.log(p / (1 - p)) if self.binary else y.mean()

        z = np.full(len(y), self.start)
        self.trees = []

        for _ in range(self.n):
            residual = y - (sigmoid(z) if self.binary else z)
            tree = Tree(**self.params).fit(x, residual)
            z += self.rate * tree.predict(x)
            self.trees.append(tree)
        return self

    def predict(self, x):
        z = self.start + self.rate * sum(tree.predict(x) for tree in self.trees)
        return sigmoid(z) if self.binary else z
