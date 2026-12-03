"""Reproduce the bank-marketing comparison without fitting on held-out records.

Run from this directory with Python 3.12.14 and requirements.txt installed.
Use --download to fetch the public UCI archive when data/source.zip is absent.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
DATA_SHA256 = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RANDOM_STATE = 42


def load_data(download: bool) -> tuple[pd.DataFrame, str]:
    """Read the documented 45,211-record version, verifying its exact bytes."""
    DATA_DIR.mkdir(exist_ok=True)
    archive = DATA_DIR / "source.zip"
    if not archive.exists():
        if not download:
            raise FileNotFoundError(
                "Missing data/source.zip. Run python analyze.py --download "
                "or download the UCI archive described in README.md."
            )
        urlretrieve(DATA_URL, archive)
    with ZipFile(archive) as outer:
        with ZipFile(io.BytesIO(outer.read("bank.zip"))) as inner:
            raw = inner.read("bank-full.csv")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError("The bank-full.csv hash differs from the verified source version.")
    (DATA_DIR / "bank-full.csv").write_bytes(raw)
    data = pd.read_csv(io.BytesIO(raw), sep=";")
    assert data.shape == (45211, 17), "Unexpected data dimensions"
    assert set(data["y"].unique()) == {"yes", "no"}
    assert not data.isna().any().any(), "Unexpected null cells"
    return data, digest


def prepare_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Use only predictors available before completion of the current call."""
    target = data["y"].eq("yes").astype(int)
    features = data.drop(columns=["y", "duration"]).copy()
    # -1 means no previous contact, not negative elapsed time. Keep that state
    # distinct from a zero-day interval after replacing its numeric sentinel.
    features["previously_contacted"] = features["pdays"].ne(-1).astype(int)
    features["pdays"] = features["pdays"].replace(-1, 0)
    assert "duration" not in features.columns
    assert features.shape[1] == 16
    return features, target


def candidate_models() -> list[tuple[str, object]]:
    """The small, prespecified grids are compared using validation AP only."""
    return [
        ("LR .1", LogisticRegression(C=0.1, max_iter=2000)),
        ("LR 1", LogisticRegression(C=1, max_iter=2000)),
        (
            "RF 5",
            RandomForestClassifier(
                n_estimators=150, min_samples_leaf=5, n_jobs=2,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "RF 20",
            RandomForestClassifier(
                n_estimators=150, min_samples_leaf=20, n_jobs=2,
                random_state=RANDOM_STATE,
            ),
        ),
    ]


def select_threshold(actual: pd.Series, probability: np.ndarray) -> float:
    """Maximize validation F1; ties choose the first (lowest) threshold."""
    precision, recall, thresholds = precision_recall_curve(actual, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-15
    )
    return float(thresholds[np.argmax(f1)])


def evaluate(
    name: str, rule: str, threshold: float,
    actual: pd.Series, probability: np.ndarray,
) -> dict:
    prediction = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(actual, prediction, labels=[0, 1]).ravel()
    assert tn + fp + fn + tp == len(actual)
    return {
        "model": name, "rule": rule, "threshold": threshold,
        "AP": average_precision_score(actual, probability),
        "ROC_AUC": roc_auc_score(actual, probability),
        "accuracy": accuracy_score(actual, prediction),
        "precision": precision_score(actual, prediction, zero_division=0),
        "recall": recall_score(actual, prediction),
        "F1": f1_score(actual, prediction),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def save_eda(data: pd.DataFrame, summary: dict) -> None:
    """Full-data plots are descriptive, not inputs to model selection."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].bar(
        list(summary["splits"]),
        [split["positive_rate"] for split in summary["splits"].values()],
    )
    axes[0].set(ylabel="Subscription rate", title="Temporal distribution shift")
    axes[1].hist(data["age"], bins=25)
    axes[1].set(xlabel="Age", ylabel="Records")
    data.groupby("poutcome")["y"].apply(
        lambda value: value.eq("yes").mean()
    ).plot.bar(ax=axes[2], rot=20)
    axes[2].set(
        ylabel="Subscription rate", title="Previous campaign outcome (full data)"
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda.png", dpi=180)
    plt.close(fig)


def run(download: bool = False) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    data, digest = load_data(download)
    features, target = prepare_features(data)
    # bank-full.csv is ordered by date. Do not shuffle: later records are held out.
    train_end = int(len(data) * 0.7)
    validation_end = int(len(data) * 0.85)
    assert (train_end, validation_end) == (31647, 38429)
    train = slice(0, train_end)
    validation = slice(train_end, validation_end)
    test = slice(validation_end, len(data))
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in features if column not in numeric]
    validation_rows = []
    fitted_models = {}
    validation_probabilities = {}

    for name, estimator in candidate_models():
        preprocessing = ColumnTransformer([
            ("n", StandardScaler(), numeric),
            ("c", OneHotEncoder(handle_unknown="ignore"), categorical),
        ])
        model = make_pipeline(preprocessing, estimator)
        started = perf_counter()
        model.fit(features.iloc[train], target.iloc[train])
        elapsed = perf_counter() - started
        probability = model.predict_proba(features.iloc[validation])[:, 1]
        validation_rows.append({
            "model": name,
            "AP": average_precision_score(target.iloc[validation], probability),
            "seconds": elapsed,
        })
        fitted_models[name] = model
        validation_probabilities[name] = probability

    pd.DataFrame(validation_rows).to_csv(RESULTS_DIR / "validation.csv", index=False)
    metrics = []
    selected = {}
    fig, axis = plt.subplots(figsize=(7, 5))
    for family in ["LR", "RF"]:
        candidates = [row for row in validation_rows if row["model"].startswith(family)]
        name = max(candidates, key=lambda row: row["AP"])["model"]
        threshold = select_threshold(
            target.iloc[validation], validation_probabilities[name]
        )
        selected[family] = {"model": name, "validation_f1_threshold": threshold}
        # Retain the training-only fitted model. No test-based retuning/refitting.
        probability = fitted_models[name].predict_proba(features.iloc[test])[:, 1]
        for rule, cutoff in [("default", 0.5), ("validation F1", threshold)]:
            metrics.append(evaluate(name, rule, cutoff, target.iloc[test], probability))
        precision, recall, _ = precision_recall_curve(target.iloc[test], probability)
        axis.plot(recall, precision, label=name)
        pd.DataFrame({
            "actual": target.iloc[test].to_numpy(), "probability": probability,
        }).to_csv(RESULTS_DIR / f"{family}_predictions.csv", index=False)

    axis.axhline(target.iloc[test].mean(), ls="--", color="gray", label="Test prevalence")
    axis.set(
        xlabel="Recall", ylabel="Precision",
        title="Chronological holdout precision-recall",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "performance.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(metrics).to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    summary = {
        "n": len(data), "nulls": int(data.isna().sum().sum()),
        "duplicates": int(data.duplicated().sum()), "sha256": digest,
        "splits": {
            name: {"n": len(target.iloc[part]), "positive_rate": float(target.iloc[part].mean())}
            for name, part in [("train", train), ("validation", validation), ("test", test)]
        },
        "selected": selected,
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    data.describe(include="all").to_csv(RESULTS_DIR / "descriptive.csv")
    save_eda(data, summary)
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download the UCI archive if missing")
    run(download=parser.parse_args().download)
