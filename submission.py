"""Обучение итогового стекинга Ridge и подготовка CSV соревнования."""

from pathlib import Path

import numpy as np
import pandas as pd

import boosting
from ensemble import fit_ridge, predict_base, stacking_inputs


def generate(
    train: pd.DataFrame, test: pd.DataFrame, template: pd.DataFrame,
    config: dict, output: Path,
) -> None:
    """Обучить Ridge на отложенных прогнозах и оценить цены тестовых машин."""
    key, target = config["id_column"], config["target"]
    rows = train.sort_values(key)
    price = rows[target].to_numpy()
    features = pd.concat(
        [rows.drop(columns=[key, target]), test.drop(columns=[key])], ignore_index=True
    )
    extended = boosting.feature_sets(features, config["boosting"]["reference_year"])["all"]
    seed = config["validation"]["seed"]
    inner = stacking_inputs(features.iloc[:len(rows)], extended.iloc[:len(rows)], price, config, seed)
    settings = config.get("ensemble", {})
    ridge = fit_ridge(inner, price, settings.get("ridge_penalty", 0.01))
    print("Внутренних фолдов для обучения Ridge:", settings.get("inner_folds", 3), flush=True)

    is_test = np.arange(len(features)) >= len(rows)
    all_prices = np.concatenate([price, np.full(len(test), np.nan)])
    base = predict_base(features, extended, all_prices, is_test, config, seed, score=False)
    predictions = ridge.predict(base)
    if predictions.shape != (len(template),) or not np.isfinite(predictions).all():
        raise ValueError("Число прогнозов или значения цен не соответствуют шаблону.")

    output.mkdir(parents=True, exist_ok=True)
    path = output / "submission.csv"
    template.assign(**{target: predictions}).to_csv(path, index=False)
    print(f"{path}: {len(predictions)} прогнозов", flush=True)
