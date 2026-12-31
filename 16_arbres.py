"""Un arbre de décision, écrit à la main, puis lu à voix haute."""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text


def gini(y):
    p = np.bincount(y, minlength=2) / len(y)
    return 1 - (p**2).sum()


def coupe(X, y):
    """Essaie chaque colonne et chaque seuil. Garde la question qui sépare le mieux."""
    m = (gini(y), None, None)
    for j in range(X.shape[1]):
        for s in np.unique(X[:, j])[:-1]:
            g = X[:, j] <= s
            v = g.mean() * gini(y[g]) + (~g).mean() * gini(y[~g])
            if v < m[0] - 1e-12:
                m = (v, j, s)
    return m


def pousse(X, y, prof):
    v, j, s = coupe(X, y) if prof else (0, None, None)
    if j is None:
        return y.mean()
    g = X[:, j] <= s
    return j, s, pousse(X[g], y[g], prof - 1), pousse(X[~g], y[~g], prof - 1)


def predit(a, x):
    while isinstance(a, tuple):
        a = a[2] if x[a[0]] <= a[1] else a[3]
    return a > 0.5


D = load_breast_cancer()
A, T, a, t = train_test_split(
    D.data, D.target, test_size=0.3, random_state=0, stratify=D.target
)
m = pousse(A, a, 3)
print(
    f"Tumeurs du sein, 569 patientes. Mon arbre, profondeur 3 : {100*np.mean([predit(m, x) == b for x, b in zip(T, t)]):.1f} %, scikit-learn : {100*DecisionTreeClassifier(max_depth=3, random_state=0).fit(A, a).score(T, t):.1f} %\n"
)
print(
    export_text(
        DecisionTreeClassifier(max_depth=2, random_state=0).fit(A, a),
        feature_names=list(D.feature_names),
        class_names=["maligne", "bénigne"],
        decimals=1,
    )
)
print("profondeur   apprentissage   examen")
for p in (1, 2, 3, 5, 8, None):
    for M in [DecisionTreeClassifier(max_depth=p, random_state=0).fit(A, a)]:
        print(f"{str(p or 'libre'):>8s} {100*M.score(A, a):12.1f} % {100*M.score(T, t):8.1f} %")
v = [
    DecisionTreeClassifier(random_state=0).fit(A[i], a[i])
    for g in range(20)
    for i in [np.random.default_rng(g).choice(len(A), len(A))]
]
print(
    f"\nInstable : 20 arbres appris sur des tirages voisins ont {len({M.tree_.feature[0] for M in v})} premières questions différentes."
)
