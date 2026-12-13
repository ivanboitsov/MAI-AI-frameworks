"""Загрузка, очистка и фиксированное разбиение выборок."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"
SEED = 42
SIZE = 15000
SOURCES = {
    "phi.zip": (
        "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
        "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a",
    ),
    "cve.csv": (
        "https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025/"
        "resolve/f19a95aa845d7b6d05b0f372ba6201bb4dfe4813/CVE_CWE_2025.csv",
        "010d53e2c818a0aae578c99d00a327b221aa2a6fcfcbe7db1a5f775df2e16891",
    ),
}
URL = (
    "URLLength DomainLength IsDomainIP TLDLength NoOfSubDomain HasObfuscation "
    "NoOfObfuscatedChar ObfuscationRatio NoOfLettersInURL LetterRatioInURL "
    "NoOfDegitsInURL DegitRatioInURL NoOfEqualsInURL NoOfQMarkInURL "
    "NoOfAmpersandInURL NoOfOtherSpecialCharsInURL SpacialCharRatioInURL IsHTTPS"
).split()
PAGE = (
    "LineOfCode LargestLineLength HasTitle HasFavicon Robots IsResponsive "
    "NoOfURLRedirect HasDescription HasSubmitButton HasPasswordField "
    "NoOfImage NoOfCSS NoOfJS NoOfSelfRef NoOfExternalRef"
).split()


def source(name):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / name
    url, expected = SOURCES[name]

    if not path.exists():
        urlretrieve(url, path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)

    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Проверьте версию и целостность {path}")

    return path


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(source("phi.zip"), usecols=["Domain", "label"] + URL + PAGE)
    print("PhiUSIIL:", len(sites))

    positive_rate = (sites.label == 0).mean()

    sites = sites.dropna().sample(frac=1, random_state=SEED).copy()
    sites["Domain"] = sites.Domain.str.lower().str.replace(r"^www\.", "", regex=True)
    sites = sites.drop_duplicates("Domain").drop_duplicates(URL + PAGE)
    sites["y"] = 1 - sites.pop("label")
    sites = sites.drop(columns="Domain")
    print("Уникальные хосты после удаления повторов признаков:", len(sites))

    cve = pd.read_csv(
        source("cve.csv"), usecols=["CVE-ID", "DESCRIPTION", "CVSS-V3", "CWE-ID"]
    )
    print("CVE:", len(cve), "без CVSS v3:", cve["CVSS-V3"].isna().sum())

    cve = cve.rename(columns={"CVSS-V3": "y", "DESCRIPTION": "text", "CWE-ID": "cwe"})
    cve = cve.dropna(subset=["text", "y"]).drop_duplicates("CVE-ID")
    cve = cve[
        cve.y.between(0, 10)
        & ~cve.text.str.contains(
            r"cvss|base score|^\s*(?:\*\*)?\s*(?:reject|reserved)", case=False
        )
    ]

    # Объединяем описания, различающиеся только числами, пунктуацией и регистром.
    key = cve.text.str.lower().str.replace("[^a-z]+", " ", regex=True).str.strip()
    cve = cve[~key.duplicated() & key.ne("")].copy()
    cve["cwe"] = cve.cwe.str.extract(r"(CWE-\d+)", expand=False).fillna("unknown")
    print(
        "Уникальные описания с оценкой:",
        len(cve),
        "без CWE:",
        (cve.cwe == "unknown").sum(),
    )

    cve = cve[["text", "cwe", "y"]]

    for name, pool in [("phishing", sites), ("cvss", cve)]:
        df = sample_rows(pool, SIZE, positive_rate if name == "phishing" else None)
        train, test = train_test_split(
            df,
            test_size=0.2,
            random_state=SEED,
            stratify=df.y if name == "phishing" else None,
        )
        # Сохраняем исходные 12 000 и исключаем из расширения все 15 000 строк.
        extra = sample_rows(
            pool.drop(df.index), 68000, positive_rate if name == "phishing" else None
        )
        addition, holdout = train_test_split(
            extra,
            test_size=16000,
            random_state=SEED,
            stratify=extra.y if name == "phishing" else None,
        )
        large = pd.concat([train, addition]).sample(frac=1, random_state=SEED)

        for part, frame in [
            ("train", train),
            ("test", test),
            ("train_80k", large),
            ("test_80k", holdout),
        ]:
            frame.to_csv(OUT / f"{name}_{part}.csv", index=False)
            print(name, part, len(frame), frame.y.mean())


def sample_rows(pool, size, positive_rate):
    if positive_rate is None:
        return pool.sample(size, random_state=SEED)
    positives = round(size * positive_rate)
    return pd.concat(
        [
            pool[pool.y == 1].sample(positives, random_state=SEED),
            pool[pool.y == 0].sample(size - positives, random_state=SEED),
        ]
    )


def load(task, part="train"):
    return pd.read_csv(OUT / f"{task}_{part}.csv")


if __name__ == "__main__":
    prepare()
