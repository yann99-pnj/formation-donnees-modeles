"""La marge la plus large, puis l'astuce du noyau."""

import numpy as np
import time
from sklearn.datasets import make_moons, make_classification
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC, LinearSVC

X, y = make_moons(400, noise=0.22, random_state=0)
print("Deux croissants imbriqués. Noyau :")
for n, m in (
    ("linéaire", SVC(kernel="linear")),
    ("polynôme, degré 3", SVC(kernel="poly", degree=3, coef0=1)),
    ("gaussien (RBF)", SVC()),
):
    print(
        f"  {n:20s} {100*cross_val_score(m, X, y, cv=5).mean():.1f} %   points d'appui : {m.fit(X, y).n_support_.sum()} sur 400"
    )
print(
    "\nLes deux réglages qui décident tout (exactitude en validation) :\n        "
    + "".join(f"  gamma={g:<6}" for g in (0.01, 0.1, 1, 10, 100))
)
for C in (0.1, 1, 10, 100):
    print(
        f"C={C:<5} "
        + "".join(
            f"{100*cross_val_score(SVC(C=C, gamma=g), X, y, cv=5).mean():10.1f} %  "
            for g in (0.01, 0.1, 1, 10, 100)
        )
    )
print("\nLe prix quand les données grossissent :")
print("     n   noyau gaussien   linéaire")
for n in (1000, 2000, 4000, 8000):
    A, a = make_classification(n, 20, n_informative=8, flip_y=0.1, random_state=0)
    f = lambda m: (lambda d: (m.fit(A, a), time.time() - d)[1])(time.time())
    print(f"{n:6d} {f(SVC()):12.2f} s {f(LinearSVC()):11.3f} s")
