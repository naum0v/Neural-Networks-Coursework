"""Формирование и чтение фиксированных фолдов."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def make_folds(price: pd.Series, settings: dict) -> np.ndarray:
    """Разбить строки, отсортированные по id, с сохранением долей ценовых групп."""
    strata = pd.qcut(price, settings["price_bins"], labels=False, duplicates="drop")
    if strata.isna().any() or strata.value_counts().min() < settings["folds"]:
        raise ValueError("Недостаточно наблюдений для стратификации по цене.")
    splitter = StratifiedKFold(settings["folds"], shuffle=True, random_state=settings["seed"])
    folds = np.zeros(len(price), dtype=int)
    for fold, (_, valid) in enumerate(splitter.split(price, strata), start=1):
        folds[valid] = fold
    return folds


def load_folds(train: pd.DataFrame, key: str, count: int, source: Path) -> np.ndarray:
    """Вернуть номера фолдов в порядке строк train."""
    assignments = pd.read_csv(source).set_index(key)
    if (
        not assignments.index.is_unique
        or len(assignments) != len(train)
        or not train[key].isin(assignments.index).all()
        or set(assignments["fold"]) != set(range(1, count + 1))
    ):
        raise ValueError("Назначения фолдов не соответствуют обучающим данным.")
    return assignments.loc[train[key], "fold"].to_numpy()
