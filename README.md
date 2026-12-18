# Pelmeni 🥟

**Piecewise-Linear Ensemble of Mildly Egregious Nonlinear Interpolators**

Два поколения пельменей в одном пакете:

- **`pelmeni.v2` — Varenik**: новый флагман, memory-augmented spline neural ensemble. Кусочно-линейное кодирование признаков → SELU-MLP → cosine-memory голова по penultimate-эмбеддингам → geometric product-of-experts с inner-валидационной калибровкой; для маленьких данных есть линейный предел.
- **`pelmeni.v1` — Pelmeni**: исходный бустинг непрерывных CPWL oblivious-деревьев на симплексе Фрейденталя–Куна. Остаётся в `pelmeni.v1` как ветеран с 9/16 честных побед и средним rank 1.56.

## Установка

```bash
pip install git+https://github.com/vn4ka/pelmeni.git
pip install "pelmeni[gpu] @ git+https://github.com/vn4ka/pelmeni.git"
```

## Пельмень в деле

```python
from pelmeni.v2 import VarenikClassifier, VarenikRegressor

clf = VarenikClassifier(n_bins=16, hidden=256, n_layers=3).fit(
    X_train, y_train, eval_set=(X_val, y_val)
)
proba = clf.predict_proba(X_test)

reg = VarenikRegressor(n_bins=16, hidden=256, n_layers=3).fit(
    X_train, y_train, eval_set=(X_val, y_val)
)
pred = reg.predict(X_test)

from pelmeni.v1 import PelmeniClassifier, PelmeniRegressor
```

`PelmeniClassifier` и `PelmeniRegressor` также доступны с верхнего уровня `pelmeni`.

## V2 Varenik: честный nested CV (16 датасетов)

Выбор конфига, early stopping и blending-коэффициента идут только по inner-fold / outer-train; внешний test трогается один раз. На малых датасетах — 5-fold inner-бэггинг, на больших — inner holdout (классификация) или 3-fold бэггинг (регрессия).

**7/16 первых мест · 11/16 в топ-2 · средний относительный отрыв от лучшего classic-соперника 1.047 (у CatBoost 1.181) · средний rank 2.63 (у CatBoost 2.44)**

| датасет | Varenik v2 | лучший classic-соперник | Varenik / лучший |
|---|---:|---|---:|
| adult | 0.2897 | XGBoost 0.2746 | 1.055 |
| airfoil | 1.2878 | XGBoost 1.3583 | 0.948 |
| breast_cancer | 0.0690 | CatBoost 0.0902 | 0.765 |
| california | 0.4636 | CatBoost 0.4409 | 1.052 |
| concrete | 3.9422 | CatBoost 3.9397 | 1.001 |
| credit_g | 0.4935 | CatBoost 0.4889 | 1.010 |
| diabetes | 54.7705 | Linear 54.8357 | 0.999 |
| digits | 0.0789 | CatBoost 0.0735 | 1.075 |
| energy | 0.6841 | CatBoost 0.9954 | 0.687 |
| friedman1 | 1.0443 | CatBoost 1.0429 | 1.001 |
| iris | 0.0778 | Linear 0.0785 | 0.990 |
| kin8nm | 0.0741 | SVM 0.0865 | 0.857 |
| magic | 0.2888 | CatBoost 0.2816 | 1.026 |
| phoneme | 0.2684 | ExtraTrees 0.2307 | 1.163 |
| spambase | 0.1794 | CatBoost 0.1304 | 1.376 |
| wine | 0.0550 | Linear 0.0560 | 0.981 |

Пельмень не врёт: абсолютного 16/16 нет; Varenik сильно забирает `breast_cancer`, `energy`, `kin8nm`, `airfoil`, `diabetes`, `iris`, `wine`, но пока проигрывает `phoneme`, `spambase`, `digits`, `adult`, `california` и `magic`.

![Varenik v2 vs best classic rival](figures/model_comparison_v2.png)

## V1 Pelmeni (архив)

Исходный CPWL-бустинг живёт в `pelmeni.v1`; его честные метрики: 9/16 первых мест, 15/16 в топ-2, средний rank 1.56. Ниже — его CV-кривые на тех же outer-фолдах.

## CV loss по шагам (v1)

Те же outer-фолды, что в честном nested CV (seed 42; 5 фолдов при n<1700, иначе 3): средний loss на отложенном фолде по шагам, лог-шкала. 500 шагов бустинга / 300 деревьев RF и ExtraTrees; после inner-выбранной остановки кривая замораживается. Pelmeni использует inner-выбранный конфиг на каждом фолде (на wine это `linear_path`, поэтому линия плоская), горизонтали — статические Linear/SVM/KNN.

![CV loss vs step](figures/val_loss_vs_step.png)

## Как пельмень лепит аппроксимацию

![Approximation gallery](figures/approx_gallery.png)
