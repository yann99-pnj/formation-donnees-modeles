"""Chaque arbre corrige les erreurs du précédent. Vingt lignes, puis les champions."""

import numpy as np
import time
import warnings

warnings.filterwarnings("ignore")
from sklearn.datasets import make_friedman1
from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
import xgboost
import lightgbm
import catboost

X, y = make_friedman1(12000, 10, noise=1, random_state=0)
A, V, T, a, v, t = X[:6000], X[6000:8000], X[8000:], y[:6000], y[6000:8000], y[8000:]
e = lambda p, t=t: np.sqrt(np.mean((p - t) ** 2))


class Boost:
    def __init__(s, n=300, pas=0.1, prof=3):
        s.n, s.pas, s.prof = n, pas, prof

    def fit(s, X, y):
        s.base = y.mean()
        s.arbres = []
        p = np.full(len(y), s.base)
        for _ in range(s.n):
            m = DecisionTreeRegressor(max_depth=s.prof, random_state=0).fit(X, y - p)
            p += s.pas * m.predict(X)
            s.arbres.append(m)  # y-p : ce qui reste à expliquer
        return s

    def etapes(s, X):
        p = np.full(len(X), s.base)
        for m in s.arbres:
            p = p + s.pas * m.predict(X)
            yield p


b = Boost().fit(A, a)
print("Mon boosting, erreur d'examen après n arbres (minimum possible 1.00) :")
print(
    "  "
    + "   ".join(
        f"{k}: {e(p):.2f}" for k, p in enumerate(b.etapes(T), 1) if k in (1, 10, 50, 100, 300)
    )
)
print("\nPas trop grand (1.0), arbres profonds (6) : apprentissage et examen se séparent")
g = Boost(300, 1.0, 6).fit(A, a)
print(
    "  "
    + "   ".join(
        f"{k}: {e(p, a):.2f} / {e(q):.2f}"
        for k, (p, q) in enumerate(zip(g.etapes(A), g.etapes(T)), 1)
        if k in (1, 3, 10, 100, 300)
    )
)
print("\nméthode                      erreur   temps   arbres gardés")


def note(n, m, k=lambda m: "", **o):
    d = time.time()
    m.fit(A, a, **o)
    d = time.time() - d
    print(f"{n:27s} {e(m.predict(T)):6.3f} {d:6.1f} s   {k(m)}")


note("régression linéaire", LinearRegression())
note("forêt aléatoire, 300", RandomForestRegressor(300, n_jobs=2, random_state=0))
note(
    "AdaBoost",
    AdaBoostRegressor(DecisionTreeRegressor(max_depth=5), n_estimators=200, random_state=0),
)
note(
    "Gradient Boosting classique",
    GradientBoostingRegressor(
        n_estimators=800, learning_rate=0.05, max_depth=4, subsample=0.7, random_state=0
    ),
)
note(
    "HistGradientBoosting",
    HistGradientBoostingRegressor(
        max_iter=3000,
        learning_rate=0.05,
        max_leaf_nodes=15,
        early_stopping=True,
        n_iter_no_change=50,
        random_state=0,
    ),
    lambda m: m.n_iter_,
)
note(
    "XGBoost",
    xgboost.XGBRegressor(
        n_estimators=3000,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.7,
        colsample_bytree=0.8,
        early_stopping_rounds=50,
        n_jobs=2,
        random_state=0,
    ),
    lambda m: m.best_iteration,
    eval_set=[(V, v)],
    verbose=False,
)
note(
    "LightGBM",
    lightgbm.LGBMRegressor(
        n_estimators=3000,
        learning_rate=0.05,
        num_leaves=15,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_jobs=2,
        random_state=0,
        verbose=-1,
    ),
    lambda m: m.best_iteration_,
    eval_set=[(V, v)],
    callbacks=[lightgbm.early_stopping(50, verbose=False)],
)
note(
    "CatBoost",
    catboost.CatBoostRegressor(
        iterations=3000,
        learning_rate=0.05,
        depth=5,
        early_stopping_rounds=50,
        verbose=0,
        random_seed=0,
        allow_writing_files=False,
        thread_count=2,
    ),
    lambda m: m.tree_count_,
    eval_set=(V, v),
)
