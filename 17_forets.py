"""Pourquoi une foule d'arbres médiocres bat un arbre soigné."""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.model_selection import cross_val_score, RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0)
J = {"tumeurs": load_breast_cancer(return_X_y=True), "chiffres": load_digits(return_X_y=True)}
print("méthode                       tumeurs   chiffres")
for n, m in (
    ("un arbre", DecisionTreeClassifier(random_state=0)),
    (
        "bagging, 200 arbres",
        BaggingClassifier(DecisionTreeClassifier(), 200, random_state=0),
    ),
    ("forêt aléatoire, 200", RandomForestClassifier(200, random_state=0)),
    ("arbres extrêmes, 200", ExtraTreesClassifier(200, random_state=0)),
):
    print(
        f"{n:28s} "
        + " ".join(
            f"{100*cross_val_score(m, X, y, cv=cv, n_jobs=2).mean():6.1f} %"
            for X, y in J.values()
        )
    )
X, y = J["chiffres"]
i = np.random.default_rng(0).permutation(len(X))
A, T, a, t = X[i[:900]], X[i[900:]], y[i[:900]], y[i[900:]]
print("\narbres   examen   estimation gratuite (hors du sac)")
for n in (1, 5, 20, 100, 500):
    m = RandomForestClassifier(n, oob_score=n >= 20, n_jobs=2, random_state=0).fit(A, a)
    print(
        f"{n:5d} {100*m.score(T, t):7.1f} %   "
        + (f"{100*m.oob_score_:.1f} %" if n >= 20 else "trop peu d'arbres")
    )
print("\nLe secret, la ressemblance entre arbres :")
for n, k in (
    ("toutes les colonnes à chaque question", None),
    ("8 colonnes au hasard, sur 64", "sqrt"),
):
    m = RandomForestClassifier(200, max_features=k, n_jobs=2, random_state=0).fit(A, a)
    E = np.array([e.predict(T).astype(int) != t for e in m.estimators_]).astype(float)
    print(
        f"  {n:40s} un arbre seul {100*(1-E.mean()):.1f} %, erreurs corrélées à {np.corrcoef(E)[np.triu_indices(200, 1)].mean():.2f}, la forêt {100*m.score(T, t):.1f} %"
    )
