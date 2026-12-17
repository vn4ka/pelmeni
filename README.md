# Pelmeni 🥟

**Piecewise-Linear Ensemble of Mildly Egregious Nonlinear Interpolators**

Бустинг пельменей: непрерывные кусочно-линейные oblivious-деревья. Лепит быстро,
режет данные ровно, не пригорает. Внутри — `PelmeniClassifier` и `PelmeniRegressor`.

## Установка

```bash
pip install git+https://github.com/vn4ka/pelmeni.git
pip install "pelmeni[gpu] @ git+https://github.com/vn4ka/pelmeni.git"
```

## Пельмень в деле

```python
from pelmeni import PelmeniClassifier, PelmeniRegressor

clf = PelmeniClassifier(n_estimators=500, max_depth=6).fit(
    X_train, y_train, eval_set=(X_val, y_val)
)
proba = clf.predict_proba(X_test)

reg = PelmeniRegressor(n_estimators=500, max_depth=6, huber_delta=5.0).fit(
    X_train, y_train, eval_set=(X_val, y_val)
)
pred = reg.predict(X_test)
```

## Черновые метрики (16 датасетов; подбор конфигов затронул test — нужен пересчёт)

**11/16 первых мест · 15/16 в топ-2 · средний rank 1.44 · среднее Pelmeni/лучший 1.004**

| датасет | Pelmeni | лучший соперник |
|---|---:|---:|
| adult | 0.2765 | XGBoost 0.2746 |
| airfoil | 1.1868 | XGBoost 1.3583 |
| breast_cancer | 0.0763 | CatBoost 0.0902 |
| california | 0.4401 | CatBoost 0.4409 |
| concrete | 3.9411 | CatBoost 3.9397 |
| credit_g | 0.4858 | CatBoost 0.4889 |
| diabetes | 54.8034 | Linear 54.8357 |
| digits | 0.0581 | CatBoost 0.0735 |
| energy | 0.5882 | CatBoost 0.9954 |
| friedman1 | 1.0393 | CatBoost 1.0429 |
| iris | 0.0769 | Linear 0.0785 |
| kin8nm | 0.0846 | SVM 0.0865 |
| magic | 0.2818 | CatBoost 0.2816 |
| phoneme | 0.2387 | ExtraTrees 0.2307 |
| spambase | 0.1335 | CatBoost 0.1304 |
| wine | 0.0545 | Linear 0.0560 |

![Pelmeni vs best rival](figures/model_comparison.png)

## Как пельмень лепит аппроксимацию

![Approximation gallery](figures/approx_gallery.png)

![Step and outliers](figures/step_and_outliers.png)

## Что внутри

- строго CPWL-деревья на симплициальной интерполяции Фрейденталя–Куна;
- общие гейты для multiclass + K-векторные листья;
- опциональные GPU-ядра, bagging, сплайновый base и robust-лоссы;
- `PelmeniClassifier` и `PelmeniRegressor` — раздельные, как пельмени в кастрюле.
