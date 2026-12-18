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

## Честный nested CV (16 датасетов; выбор только по inner-fold)

**9/16 первых мест · 15/16 в топ-2 · средний rank 1.56 — 1-е место среди 10 моделей (CatBoost 2.63, XGBoost 4.63)**

| датасет | Pelmeni | лучший соперник | rank |
|---|---:|---:|---:|
| adult | 0.2771 | XGBoost 0.2746 | 4 |
| airfoil | 1.1601 | XGBoost 1.3583 | 1 |
| breast_cancer | 0.0784 | CatBoost 0.0902 | 1 |
| california | 0.4392 | CatBoost 0.4409 | 1 |
| concrete | 3.9876 | CatBoost 3.9397 | 2 |
| credit_g | 0.4922 | CatBoost 0.4889 | 2 |
| diabetes | 54.7705 | Linear 54.8357 | 1 |
| digits | 0.0623 | CatBoost 0.0735 | 1 |
| energy | 0.4951 | CatBoost 0.9954 | 1 |
| friedman1 | 1.0502 | CatBoost 1.0429 | 2 |
| iris | 0.0776 | Linear 0.0785 | 1 |
| kin8nm | 0.0846 | SVM 0.0865 | 1 |
| magic | 0.2816 | CatBoost 0.2816 | 2 |
| phoneme | 0.2418 | ExtraTrees 0.2307 | 2 |
| spambase | 0.1322 | CatBoost 0.1304 | 2 |
| wine | 0.0547 | Linear 0.0560 | 1 |

Пельмень не врёт: абсолютного 16/16 пока нет — не дожаты `adult`, `concrete`, `credit_g`, `friedman1`, `magic`, `phoneme`, `spambase`.

![Pelmeni vs best rival](figures/model_comparison.png)

## CV loss по шагам

Те же outer-фолды, что в честном nested CV (seed 42; 5 фолдов при n<1700, иначе 3): средний loss на отложенном фолде по шагам, лог-шкала. 500 шагов бустинга / 300 деревьев RF и ExtraTrees; после inner-выбранной остановки кривая замораживается. Pelmeni использует inner-выбранный конфиг на каждом фолде (на wine это `linear_path`, поэтому линия плоская), горизонтали — статические Linear/SVM/KNN.

![CV loss vs step](figures/val_loss_vs_step.png)

## Как пельмень лепит аппроксимацию

![Approximation gallery](figures/approx_gallery.png)
