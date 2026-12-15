"""Сравнение классических регрессоров на зафиксированных фолдах."""

import json
import warnings
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from validation import load_folds

NUMERIC = ["model_year", "milage"]
CONTROLS = {
    "ridge": "ridge_onehot", "lasso": "lasso_onehot", "elasticnet": "elasticnet_onehot",
    "knn": "knn_raw", "forest": "forest_ordinal",
}


def preprocess(
    features: pd.DataFrame, encoding: str, missing: str, scale: bool
) -> ColumnTransformer:
    """Настроить обработку признаков внутри обучающего фолда."""
    numeric_steps = [SimpleImputer(strategy="median")]
    if scale:
        numeric_steps.append(StandardScaler())
    transformers = [("numeric", make_pipeline(*numeric_steps), NUMERIC)]
    if encoding != "numeric":
        categorical = features.columns.difference(NUMERIC).tolist()
        encoder = (
            OneHotEncoder(handle_unknown="ignore")
            if encoding == "onehot"
            else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        )
        imputer = (
            SimpleImputer(strategy="constant", fill_value="__missing__")
            if missing == "category"
            else SimpleImputer(strategy="most_frequent")
        )
        transformers.append(("categorical", make_pipeline(imputer, encoder), categorical))
    return ColumnTransformer(transformers)


def experiments(seed: int, settings: dict | None = None) -> list:
    """Сохранить базовые модели и добавить варианты с той же предобработкой."""
    settings = settings or {}
    max_iter = settings.get("max_iter", 4000)
    ridge = Ridge(alpha=settings.get("ridge_alpha", 10), solver="lsqr", tol=1e-6)
    lasso = Lasso(alpha=settings.get("lasso_alpha", 25), max_iter=max_iter)
    elastic = ElasticNet(
        alpha=settings.get("elasticnet_alpha", 1),
        l1_ratio=settings.get("elasticnet_l1_ratio", 0.9),
        max_iter=max_iter,
    )
    knn = KNeighborsRegressor(algorithm="kd_tree", **settings.get("knn", {"n_neighbors": 50}))
    tree_params = settings.get("tree", {"max_depth": 16, "min_samples_leaf": 15})
    tree = DecisionTreeRegressor(random_state=seed, **tree_params)
    forest_params = settings.get("forest", {
        "n_estimators": 80, "max_depth": 16, "min_samples_leaf": 10, "max_samples": 0.65,
    })
    forest = RandomForestRegressor(random_state=seed, n_jobs=2, **forest_params)
    models = [
        ("linear_onehot", LinearRegression(), "onehot", "category", True),
        ("ridge_onehot", ridge, "onehot", "category", True),
        ("ridge_mode", clone(ridge), "onehot", "mode", True),
        ("ridge_ordinal", clone(ridge), "ordinal", "category", True),
        ("lasso_onehot", lasso, "onehot", "category", True),
        ("elasticnet_onehot", elastic, "onehot", "category", True),
        ("knn_raw", knn, "numeric", "median", False),
        ("knn_scaled", clone(knn), "numeric", "median", True),
        ("tree_ordinal", tree, "ordinal", "category", False),
        ("forest_ordinal", forest, "ordinal", "category", False),
    ]
    by_name = {name: (model, steps) for name, model, *steps in models}
    for name, params in settings.get("variants", {}).items():
        family = name.split("_")[0]
        if family not in CONTROLS or name in by_name:
            raise ValueError(f"Неизвестное семейство или повтор имени: {name}")
        model, steps = by_name[CONTROLS[family]]
        models.append((name, clone(model).set_params(**params), *steps))
    return models


def plot_variants(summary: pd.DataFrame, output: Path) -> None:
    """Сопоставить RMSE с контрольным вариантом каждого семейства."""
    differences = {}
    for family, control in CONTROLS.items():
        for name in summary.index:
            if name.startswith(family + "_") and name != control:
                differences[name] = summary.at[name, "oof_rmse"] - summary.at[control, "oof_rmse"]
    delta = pd.Series(differences).sort_values()
    fig, axis = plt.subplots(figsize=(9, 6), layout="constrained")
    bars = axis.barh(delta.index, delta, color=np.where(delta < 0, "#087F73", "#BE592F"))
    axis.axvline(0, color="#475569", linewidth=1)
    axis.bar_label(bars, fmt="%+.1f", padding=4)
    axis.margins(x=0.20)
    axis.set(title="Изменение RMSE относительно базовой настройки каждой модели",
             xlabel="Разница RMSE, долл.   •   Отрицательные значения означают улучшение")
    fig.savefig(output / "variants.svg", metadata={"Date": None})
    plt.close(fig)


def evaluate(train: pd.DataFrame, config: dict, output: Path, folds_file: Path) -> None:
    """Обучить модели на общих фолдах и сохранить ошибки и время."""
    key, target = config["id_column"], config["target"]
    settings = config["validation"]
    expected_folds = set(range(1, settings["folds"] + 1))
    rows = train.sort_values(key)
    folds = load_folds(rows, key, settings["folds"], folds_file)
    features, price = rows.drop(columns=[key, target]), rows[target].to_numpy()
    records = []
    models = experiments(settings["seed"], config.get("classical"))
    for name, model, encoding, missing, scale in models:
        for fold in sorted(expected_folds):
            valid = folds == fold
            pipeline = make_pipeline(preprocess(features, encoding, missing, scale), model)
            started = perf_counter()
            with warnings.catch_warnings(record=True) as fit_warnings:
                warnings.simplefilter("always", ConvergenceWarning)
                pipeline.fit(features.loc[~valid], price[~valid])
            fit_seconds = perf_counter() - started
            started = perf_counter()
            errors = pipeline.predict(features.loc[valid]) - price[valid]
            predict_seconds = perf_counter() - started
            if not np.isfinite(errors).all():
                raise ValueError(f"Некорректные прогнозы модели {name} на фолде {fold}.")
            records.append({
                "model": name, "fold": fold, "rows": int(valid.sum()),
                "squared_error": float(errors @ errors),
                "rmse": float(np.sqrt(np.mean(errors ** 2))),
                "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                "convergence_warnings": sum(
                    issubclass(item.category, ConvergenceWarning) for item in fit_warnings
                ),
            })
        print(f"Завершено: {name}", flush=True)

    details = pd.DataFrame(records)
    totals = details.groupby("model").sum(numeric_only=True)
    summary = totals[["fit_seconds", "predict_seconds", "convergence_warnings"]].assign(
        oof_rmse=np.sqrt(totals["squared_error"] / totals["rows"])
    ).sort_values("oof_rmse")
    output.mkdir(parents=True, exist_ok=True)
    details.to_csv(output / "rmse_by_fold.csv", index=False)
    summary.to_csv(output / "classical.csv")
    plot_variants(summary, output)
    print("CLASSICAL " + json.dumps(summary.reset_index().to_dict(orient="records")), flush=True)
