"""Обучение итогового стекинга Ridge и подготовка CSV соревнования."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import boosting
from ensemble import cross_validate, fit_ridge, predict_base, stacking_inputs
from validation import make_folds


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


def run_final(
    train: pd.DataFrame, test: pd.DataFrame, template: pd.DataFrame,
    config: dict, output: Path,
) -> None:
    """Проверить стекинг на внешних фолдах и обучить его заново для Kaggle."""
    key, target = config["id_column"], config["target"]
    rows = train.sort_values(key).reset_index(drop=True)
    folds = make_folds(rows[target], config["validation"])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        work = Path(directory)
        _, scores, details = cross_validate(rows, folds, config)
        ridge = scores.loc[scores["model"] == "stack_ridge"].iloc[0]
        print(f"Ridge OOF: RMSE = {ridge.rmse:.2f}, MAE = {ridge.mae:.2f}", flush=True)

        pd.DataFrame({key: rows[key], "fold": folds}).to_csv(work / "folds.csv", index=False)
        scores.to_csv(work / "metrics.csv", index=False)
        details.to_csv(work / "rmse_by_fold.csv", index=False)
        generate(rows, test, template, config, work)
        for file in work.iterdir():
            file.replace(output / file.name)
    print(f"Метрики и submission.csv сохранены в {output.resolve()}", flush=True)
