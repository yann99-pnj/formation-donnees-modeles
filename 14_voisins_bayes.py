"""Les voisins ne calculent rien d'avance. Bayes calcule presque rien. Les deux surprennent."""

import numpy as np
import time
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier

X, y = load_digits(return_X_y=True)
s = lambda m, X=X, y=y: 100 * cross_val_score(m, X, y, cv=5).mean()
print("Chiffres manuscrits, 1 797 images de 64 pixels. Voisins consultés :")
print(
    "  "
    + "   ".join(f"k={k}: {s(KNeighborsClassifier(k)):.1f} %" for k in (1, 3, 5, 15, 50, 300))
)
r = np.random.default_rng(0)
print(
    "\nLa malédiction des dimensions : distance au plus proche / distance au plus loin, 500 points au hasard"
)
print(
    "  "
    + "   ".join(
        f"{d} colonnes: {np.mean([(lambda q: q.min()/q.max())(np.linalg.norm(P-r.random(d), axis=1)) for _ in range(20)]):.2f}"
        for d in (2, 10, 100, 1000)
        for P in [r.random((500, d))]
    )
)
Xb, yb = load_breast_cancer(return_X_y=True)
print("\nméthode                     chiffres   tumeurs   temps d'apprentissage")
for n, m in (
    ("5 voisins", KNeighborsClassifier()),
    ("Bayes naïf gaussien", GaussianNB()),
    ("discriminante linéaire", LinearDiscriminantAnalysis()),
    ("discriminante quadratique", QuadraticDiscriminantAnalysis(reg_param=0.1)),
):
    d = time.time()
    for _ in range(5):
        m.fit(X, y)
    d = (time.time() - d) / 5 * 1000
    print(f"{n:27s} {s(m):6.1f} % {s(m, Xb, yb):7.1f} % {d:10.0f} ms")
M = [
    "gagnez un million cliquez vite",
    "offre gratuite cliquez ici",
    "argent facile gagnez vite",
    "réunion demain à dix heures",
    "voici le rapport de stage",
    "peux-tu relire mon rapport demain",
]
e = np.array([1, 1, 1, 0, 0, 0])
from sklearn.feature_extraction.text import CountVectorizer

v = CountVectorizer().fit(M)
b = MultinomialNB().fit(v.transform(M), e)
print("\nFiltre à courriels, six exemples suffisent :")
for t in ("cliquez vite pour gagner", "le rapport est prêt demain"):
    print(f"  « {t} » : indésirable à {100*b.predict_proba(v.transform([t]))[0, 1]:.0f} %")
