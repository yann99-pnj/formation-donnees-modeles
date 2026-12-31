"""Projet 2 : le grand tournoi. Quinze algorithmes, cinq jeux de données, mêmes règles pour tous."""

import numpy as np
import time
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost
import lightgbm
import catboost
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_wine,
    make_moons,
    make_classification,
)
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

J = {
    "tumeurs": load_breast_cancer(return_X_y=True),
    "chiffres": load_digits(return_X_y=True),
    "vins": load_wine(return_X_y=True),
    "croissants": make_moons(600, noise=0.25, random_state=0),
    "complexe": make_classification(
        1500, 25, n_informative=10, n_clusters_per_class=4, flip_y=0.05, random_state=0
    ),
}
z = lambda m: make_pipeline(StandardScaler(), m)
A = {
    "Régression logistique": z(LogisticRegression(max_iter=2000)),
    "Discriminante linéaire": LinearDiscriminantAnalysis(),
    "Discriminante quadratique": z(QuadraticDiscriminantAnalysis(reg_param=0.1)),
    "Bayes naïf": GaussianNB(),
    "5 voisins": z(KNeighborsClassifier()),
    "SVM linéaire": z(SVC(kernel="linear")),
    "SVM gaussien": z(SVC(C=3)),
    "Arbre": DecisionTreeClassifier(max_depth=8, random_state=0),
    "Forêt aléatoire": RandomForestClassifier(200, random_state=0),
    "Arbres extrêmes": ExtraTreesClassifier(200, random_state=0),
    "AdaBoost": AdaBoostClassifier(
        DecisionTreeClassifier(max_depth=2), n_estimators=150, random_state=0
    ),
    "XGBoost": xgboost.XGBClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=4, n_jobs=1, random_state=0
    ),
    "LightGBM": lightgbm.LGBMClassifier(
        n_estimators=200, learning_rate=0.1, num_leaves=15, n_jobs=1, verbose=-1, random_state=0
    ),
    "CatBoost": catboost.CatBoostClassifier(
        iterations=200,
        learning_rate=0.1,
        depth=4,
        verbose=0,
        thread_count=1,
        allow_writing_files=False,
        random_seed=0,
    ),
    "Réseau (100, 50)": z(MLPClassifier((100, 50), alpha=0.01, max_iter=400, random_state=0)),
}
S = np.zeros((len(A), len(J)))
D = np.zeros(len(A))
E = np.zeros_like(S)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0)
for i, m in enumerate(A.values()):
    for j, (X, y) in enumerate(J.values()):
        r = cross_validate(m, X, y, cv=cv, n_jobs=2)
        S[i, j], E[i, j] = 100 * r["test_score"].mean(), 100 * r["test_score"].std()
        D[i] += r["fit_time"].mean()
rang = np.array([[1 + np.sum(S[:, j] > S[i, j]) for j in range(len(J))] for i in range(len(A))])
o = np.argsort(rang.mean(1))
print(
    "algorithme                 "
    + "".join(f"{n:>11s}" for n in J)
    + "   rang moyen   apprentissage"
)
for i in o:
    print(
        f"{list(A)[i]:27s}"
        + "".join(f"{s:10.1f} " for s in S[i])
        + f"{rang[i].mean():11.1f} {D[i]:12.2f} s"
    )
print("\nVainqueurs :", ", ".join(f"{n} -> {list(A)[k]}" for n, k in zip(J, S.argmax(0))))
print(
    f"Hasard du découpage : ±{E.mean():.1f} points en moyenne. Des écarts plus petits ne veulent rien dire."
)
fig, ax = plt.subplots(figsize=(8.6, 6))
Q = (S - S.min(0)) / np.ptp(S, axis=0)
ax.imshow(Q[o], cmap="YlGn", aspect="auto", vmin=0, vmax=1.15)
ax.set_xticks(range(len(J)), J)
ax.set_yticks(range(len(A)), [list(A)[i] for i in o])
ax.xaxis.tick_top()
ax.tick_params(length=0)
for l, i in enumerate(o):
    for j in range(len(J)):
        ax.text(
            j,
            l,
            f"{S[i, j]:.1f}".replace(".", ","),
            ha="center",
            va="center",
            weight="bold" if S[i, j] == S[:, j].max() else "normal",
            color="white" if Q[i, j] > 0.85 else "#1d1918",
        )
for s in ax.spines.values():
    s.set_visible(False)
plt.tight_layout()
plt.savefig("tournoi.webp", dpi=100)
