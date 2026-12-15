# Эксперименты и результаты

[На главную](../README.md) · [Итоговый запуск](final/README.md) · [Разбор ошибок](ensemble/README.md#где-возникают-большие-ошибки)

## Этапы и содержимое папки

В [README.md](README.md) собраны ссылки на отчёты, исходники и команды запуска. В каждой папке есть свой README с выводами, графиками или таблицами и описанием файлов.

| Этап | Файл или папка | Что проверялось | Исходники |
|---|---|---|---|
| 1 | [data-check.json](data-check.json) | Размеры выборок, состав признаков и порядок идентификаторов | [main.py](../main.py) |
| 2 | [eda/](eda/README.md) | Распределение цен, пропуски, повторы и различия выборок | [eda.ipynb](../eda.ipynb) |
| 3 | [validation/](validation/README.md) | Разбиение на пять фолдов и три базовых прогноза | [baselines.py](../baselines.py), [validation.py](../validation.py) |
| 4 и 9 | [classical/](classical/README.md) | 10 исходных и 13 дополнительных конфигураций регрессоров | [classical.py](../classical.py) |
| 5 | [boosting/](boosting/README.md) | 21 вариант CatBoost, LightGBM и XGBoost с разными признаками и параметрами | [boosting.py](../boosting.py) |
| 6 | [mlp/](mlp/README.md) | 14 конфигураций полносвязной нейросети и кривые обучения | [neural.py](../neural.py) |
| 7 | [ensemble/](ensemble/README.md) | Два способа усреднения, два варианта стекинга и ошибки по группам автомобилей | [ensemble.py](../ensemble.py) |
| 8 | [submission.json](submission.json) | Оценки Kaggle для отправки № 59172660, версии библиотек и контрольная сумма CSV | [submission.py](../submission.py) |
| 10 | [final/](final/README.md) | Полный запуск из чистой копии проекта и сравнение двух вариантов леса в стекинге | [main.py](../main.py), [submission.py](../submission.py) |

## Как читать результаты

- [Сводная таблица этапов 3–9](ensemble/all_models.csv) содержит 65 конфигураций. Столбец `oof_rmse` показывает ошибку по всем 188 533 отложенным прогнозам в долларах. Чем меньше RMSE, тем лучше. В таблицу вошёл исходный стекинг с минимумом 10 объектов в листе леса.
- [Сравнение на этапе 10](final/comparison.csv) содержит по семь методов для каждого порога, 10 и 25. У текущего стекинга (`stack_ridge`, `min_samples_leaf = 25`) RMSE равен **72 564,18 $**. [Результаты по фолдам](final/by_fold.csv)
- [Оценки Kaggle](submission.json) получены на скрытых ценах тестовой выборки только для варианта с порогом 10. При RMSE 72 566,31 на пяти фолдах оценки Public и Private составили 72 198,49803 и 63 126,17346 доллара соответственно.

## Как повторить эксперименты

Подготовьте [проект и данные в Kaggle](../README.md#запуск-в-kaggle). Команды ниже выполняются в ячейках ноутбука из корня проекта. Для **текущего ансамбля** достаточно одной команды. Результаты предыдущих этапов ей не нужны.

```python
!python main.py --stage final
```

Для отдельных экспериментов с регрессорами, бустингами, MLP и ансамблями сначала выполните этап 3. Он создаст файл `results/validation/folds.csv`. Путь к другому файлу разбиения задаётся через `--folds-file`.

| Этап | Действие в Kaggle |
|---|---|
| 1 | `!python main.py --stage check` |
| 2 | Выполните все ячейки [eda.ipynb](../eda.ipynb) с подключёнными данными соревнования. |
| 3 | `!python main.py --stage baselines` |
| 4 и 9 | `!python main.py --stage classical` |
| 5 | `!python main.py --stage boosting` для всех библиотек. Для одной добавьте, например, `--estimator catboost`. |
| 6 | `!python main.py --stage mlp` |

### Исходная конфигурация этапов 7 и 8

Скопируйте [config.toml](../config.toml) в `trial.toml`. В разделе `[ensemble]` замените `forest_model = "forest_large_leaf"` на `forest_model = "forest_ordinal"`. Так восстанавливается порог 10, использованный при отправке на Kaggle.

```python
!python main.py --stage ensemble --config trial.toml --output-dir trial/ensemble
!python main.py --stage submission --config trial.toml --output-dir trial/submission
```

Первая команда сравнивает ансамбли. Для сводной таблицы она читает готовые метрики из папок `validation/`, `classical/`, `boosting/` и `mlp/` внутри `results/`. Вторая команда независимо формирует внутренние фолды и сохраняет `trial/submission/submission.csv`. Отправка на Kaggle выполняется отдельно. При повторном обучении нейросети [прогнозы могут немного измениться](final/README.md#результаты).

## Как изменить настройки

Сохраните копию [config.toml](../config.toml) под новым именем и укажите её через `--config`. Следующая команда сохранит результаты в отдельной папке.

```bash
python main.py --stage classical --config trial.toml --output-dir trial/classical
```

| Раздел | Что меняет |
|---|---|
| `[validation]` | Число фолдов, количество ценовых групп и начальное значение генератора случайных чисел. Режим `final` создаёт разбиение сам. Для отдельных экспериментов сначала создайте новые фолды командой `python main.py --stage baselines --config trial.toml --output-dir trial/validation`, затем добавьте к запуску моделей `--config trial.toml --folds-file trial/validation/folds.csv`. |
| `[classical]` и `[classical.variants]` | Базовые параметры регрессоров и отдельные варианты сравнения. Например, `knn_large` меняет число соседей с 50 до 100 при том же способе обработки входных данных. |
| `[boosting.profiles]` | Число итераций, глубина деревьев и шаг обучения в профилях `base`, `slower` и `deeper`. |
| `[mlp]` | Базовая архитектура и обучение нейросети. Именованные эксперименты переопределяют отдельные настройки. Например, `huber` выбирает функцию потерь Huber. |
| `[ensemble]` | Профиль CatBoost, варианты случайного леса и MLP, число внутренних фолдов и штраф Ridge. Веса для взвешенного среднего идут в порядке CatBoost, случайный лес, MLP. |

Для сравнения с опубликованными результатами используйте исходные пять фолдов. Итоговый стекинг использует явно заданные модели. Сортировка таблицы RMSE на их выбор не влияет.

<details>
<summary>Архив приватных запусков Kaggle для владельца проекта</summary>

Все таблицы и графики для проверки работы доступны в разделах выше. Ссылки ниже открываются с доступом к приватным ноутбукам.

- [eda](https://www.kaggle.com/code/naum0v7/used-car-prices-eda) · [baselines](https://www.kaggle.com/code/naum0v7/used-car-prices-baselines) · [classical-tuning](https://www.kaggle.com/code/naum0v7/used-car-prices-classical-tuning)
- [catboost](https://www.kaggle.com/code/naum0v7/used-car-prices-catboost) · [lightgbm](https://www.kaggle.com/code/naum0v7/used-car-prices-lightgbm) · [xgboost](https://www.kaggle.com/code/naum0v7/used-car-prices-xgboost) · [mlp](https://www.kaggle.com/code/naum0v7/used-car-prices-mlp) · [ensembles](https://www.kaggle.com/code/naum0v7/used-car-prices-ensembles/output)
- [final-original](https://www.kaggle.com/code/naum0v7/used-car-prices-final-original) · [final-leaf25](https://www.kaggle.com/code/naum0v7/used-car-prices-final-leaf25) · [final-comparison](https://www.kaggle.com/code/naum0v7/used-car-prices-final-comparison)

</details>
