"""Et si la réponse elle-même est fausse ? Trouver les mauvaises étiquettes."""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import cross_val_predict, train_test_split

X, y = load_digits(return_X_y=True)
X = X / 16
A, T, a, t = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
r = np.random.default_rng(0)
f = lambda: ExtraTreesClassifier(300, n_jobs=2, random_state=0)
print(
    "étiquettes fausses   régression logistique   forêt   (exactitude sur des étiquettes justes)"
)
for p in (0, 0.1, 0.2, 0.4):
    s = a.copy()
    k = r.random(len(a)) < p
    s[k] = (s[k] + r.integers(1, 10, k.sum())) % 10
    print(
        f"{100*p:10.0f} % {100*LogisticRegression(max_iter=3000).fit(A, s).score(T, t):19.1f} % {100*f().fit(A, s).score(T, t):10.1f} %"
    )
s = a.copy()
k = r.random(len(a)) < 0.1
s[k] = (s[k] + r.integers(1, 10, k.sum())) % 10
P = cross_val_predict(f(), A, s, cv=5, method="predict_proba")
conf = P[np.arange(len(s)), s]
o = np.argsort(conf)
print(f"\n{k.sum()} erreurs cachées parmi {len(s)}. Les moins crédibles d'abord :")
for n in (50, 100, 150, 200):
    print(
        f"  relire {n:3d} images -> {k[o[:n]].sum():3d} erreurs trouvées ({100*k[o[:n]].sum()/k.sum():.0f} %)"
    )
