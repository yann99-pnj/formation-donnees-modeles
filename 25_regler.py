"""Le même budget de 40 essais : grille, hasard, ou recherche guidée ?"""

import numpy as np
import optuna
import lightgbm
import warnings

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.ERROR)
from sklearn.datasets import make_friedman1
from sklearn.model_selection import cross_val_score

X, y = make_friedman1(3000, 15, noise=1, random_state=1)
A, T, a, t = X[:1000], X[1000:], y[:1000], y[1000:]


def modele(pas, feuilles, mini, lignes, l2):
    return lightgbm.LGBMRegressor(
        n_estimators=250,
        learning_rate=pas,
        num_leaves=feuilles,
        min_child_samples=mini,
        subsample=lignes,
        subsample_freq=1,
        reg_lambda=l2,
        n_jobs=2,
        verbose=-1,
        random_state=0,
    )


note = lambda k: -cross_val_score(
    modele(**k), A, a, cv=4, scoring="neg_root_mean_squared_error"
).mean()
exam = lambda k: np.sqrt(np.mean((modele(**k).fit(A, a).predict(T) - t) ** 2))
D = dict(pas=0.1, feuilles=31, mini=20, lignes=1.0, l2=0.0)
print(f"réglages d'origine                 validation {note(D):.3f}   examen {exam(D):.3f}")
G = [
    dict(pas=p, feuilles=f, mini=m, lignes=l, l2=0.0)
    for p in (0.02, 0.06, 0.1, 0.2, 0.3)
    for f in (7, 31)
    for m in (10, 40)
    for l in (0.6, 1.0)
]
g = min(G, key=note)
print(
    f"grille, {len(G)} essais                  validation {note(g):.3f}   examen {exam(g):.3f}"
)


def cherche(S, n=40):
    e = optuna.create_study(sampler=S)
    e.optimize(
        lambda o: note(
            dict(
                pas=o.suggest_float("pas", 0.01, 0.3, log=True),
                feuilles=o.suggest_int("feuilles", 3, 64, log=True),
                mini=o.suggest_int("mini", 3, 80),
                lignes=o.suggest_float("lignes", 0.4, 1),
                l2=o.suggest_float("l2", 1e-3, 30, log=True),
            )
        ),
        n,
    )
    return e


for n, S in (
    ("hasard, 40 essais", optuna.samplers.RandomSampler),
    ("guidé (Optuna), 40 essais", optuna.samplers.TPESampler),
):
    R = [cherche(S(seed=s)) for s in range(3)]
    print(
        f"{n:34s} validation {np.mean([e.best_value for e in R]):.3f}   examen {np.mean([exam(e.best_params) for e in R]):.3f}   (moyenne de 3 recherches)"
    )
e = R[0]
print("\nMeilleur réglage :", {k: round(v, 3) for k, v in e.best_params.items()})
print(
    "Importance :",
    {
        k: f"{100*v:.0f} %"
        for k, v in optuna.importance.get_param_importances(
            e, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0)
        ).items()
    },
)
