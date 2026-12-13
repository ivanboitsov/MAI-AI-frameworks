"""Единый протокол экспериментов для пяти лабораторных."""

import numpy as np
import pandas as pd

from sklearn import ensemble, linear_model, metrics, neighbors, tree
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from . import models
from .data import PAGE, ROOT, SEED, URL, load

NAMES = ["KNN", "Линейные модели", "Дерево", "Случайный лес", "Бустинг"]
TASKS = ["phishing", "cvss"]
MAIN = {"phishing": "F1", "cvss": "MAE"}
BASE = "Базовый"
BEST = "После подбора"


def features(train, valid, task, extra):
    """Все преобразования с обучаемыми параметрами видят только train."""

    if task == "phishing":
        cols = URL + PAGE if extra else URL
        x, v = train[cols].to_numpy(float), valid[cols].to_numpy(float)
    else:
        tfidf = TfidfVectorizer(min_df=5, max_features=4000, sublinear_tf=True)
        svd = TruncatedSVD(n_components=32, random_state=SEED)
        svd.fit(tfidf.fit_transform(train.text))
        x = svd.transform(tfidf.transform(train.text))
        v = svd.transform(tfidf.transform(valid.text))

        if extra:
            encoder = OneHotEncoder(
                max_categories=20, handle_unknown="ignore", sparse_output=False
            )
            x = np.column_stack([x, encoder.fit_transform(train[["cwe"]])])
            v = np.column_stack([v, encoder.transform(valid[["cwe"]])])

    scaler = StandardScaler().fit(x)
    return scaler.transform(x), scaler.transform(v)


def parameters(lab, task, tune):
    binary = task == "phishing"

    if lab == 1:
        return dict(n_neighbors=11, weights="distance") if tune else dict(n_neighbors=5)

    if lab == 2:
        if binary:
            return dict(C=10.0 if tune else 1.0)
        return dict(alpha=50.0) if tune else {}

    if lab == 3:
        return dict(max_depth=10 if tune else 5, min_samples_leaf=10)

    if lab == 4:
        return dict(
            n_estimators=25,
            max_depth=12 if tune else 6,
            min_samples_leaf=5,
            random_state=SEED,
        )

    return dict(
        n_estimators=60 if tune else 25,
        max_depth=3,
        min_samples_leaf=10,
        learning_rate=0.15,
        random_state=SEED,
    )


def build(lab, task, tune, own=False):
    p = parameters(lab, task, tune)
    binary = task == "phishing"

    if own:
        cls = [
            models.Neighbors,
            models.Linear,
            models.Tree,
            models.Forest,
            models.Boost,
        ][lab - 1]
        return cls(binary=binary, **p) if lab in (2, 5) else cls(**p)

    if lab == 2:
        if binary:
            return linear_model.LogisticRegression(max_iter=1000, **p)
        return linear_model.Ridge(**p) if tune else linear_model.LinearRegression()

    if lab == 4:
        p["max_features"] = "sqrt"
    classes = {
        1: (neighbors.KNeighborsClassifier, neighbors.KNeighborsRegressor),
        3: (tree.DecisionTreeClassifier, tree.DecisionTreeRegressor),
        4: (ensemble.RandomForestClassifier, ensemble.RandomForestRegressor),
        5: (ensemble.GradientBoostingClassifier, ensemble.GradientBoostingRegressor),
    }

    if lab == 3:
        p["random_state"] = SEED
    return classes[lab][0 if binary else 1](**p)


def predict(model, x, task, own):
    if task == "phishing" and not own:
        return model.predict_proba(x)[:, 1]
    return model.predict(x)


def scores(task, y, pred):
    if task == "phishing":
        label = pred > 0.5
        return dict(
            F1=metrics.f1_score(y, label),
            Recall=metrics.recall_score(y, label),
            Precision=metrics.precision_score(y, label, zero_division=0),
            Accuracy=metrics.accuracy_score(y, label),
            AUC=metrics.roc_auc_score(y, pred),
        )

    return dict(
        MAE=metrics.mean_absolute_error(y, pred),
        RMSE=metrics.root_mean_squared_error(y, pred),
        R2=metrics.r2_score(y, pred),
        Within1=np.mean(np.abs(y - pred) <= 1),
    )


@threadpool_limits.wrap(limits=1)
def search(lab, task):
    data = load(task)
    splitter = StratifiedKFold if task == "phishing" else KFold
    folds = splitter(n_splits=3, shuffle=True, random_state=SEED)
    metric = MAIN[task]
    rows = []

    for fold, (i, j) in enumerate(folds.split(data, data.y), 1):
        train, valid = data.iloc[i], data.iloc[j]

        for extra in [False, True]:
            x, v = features(train, valid, task, extra)

            for tune in [False, True]:
                model = build(lab, task, tune).fit(x, train.y.to_numpy())
                score = scores(task, valid.y, predict(model, v, task, False))[metric]
                rows.append([extra, tune, fold, score])

    table = pd.DataFrame(rows, columns=["extra", "tune", "fold", metric])

    summary = table.pivot(index=["extra", "tune"], columns="fold", values=metric)
    summary["std"] = summary.std(axis=1)
    summary[metric] = summary[[1, 2, 3]].mean(axis=1)

    return summary.sort_values(metric, ascending=task == "cvss", kind="stable")


@threadpool_limits.wrap(limits=1)
def evaluate(lab, task, config, own):
    """Базовая конфигурация и победитель CV на одном отложенном тесте."""

    train, test = load(task), load(task, "test")
    rows, predictions = [], {}

    for mode, (extra, tune) in [(BASE, (False, False)), (BEST, config)]:
        x, v = features(train, test, task, extra)
        model = build(lab, task, tune, own).fit(x, train.y.to_numpy())
        pred = predict(model, v, task, own)
        predictions[mode] = pred
        rows.append(
            dict(
                algorithm=NAMES[lab - 1],
                implementation="Своя" if own else "sklearn",
                mode=mode,
                extra=extra,
                tune=tune,
                **scores(task, test.y, pred),
            )
        )
    return pd.DataFrame(rows), predictions


def save(lab, task, frames):
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)

    table = pd.concat(frames, ignore_index=True)
    table.to_csv(folder / f"{lab}_{task}.csv", index=False)

    return table


def results(task):
    return pd.concat(
        [pd.read_csv(ROOT / f"results/{lab}_{task}.csv") for lab in range(1, 6)],
        ignore_index=True,
    )
