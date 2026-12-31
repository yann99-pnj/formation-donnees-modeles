"""Créer la bonne colonne vaut mieux que changer d'algorithme. Et enlever les mauvaises aide."""

import numpy as np
import warnings

warnings.filterwarnings("ignore")
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.feature_selection import mutual_info_regression, SelectFromModel, RFECV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

r = np.random.default_rng(0)
n = 800
L, l, d = r.uniform(1, 9, n), r.uniform(1, 9, n), r.uniform(0, 7, n)
t = 3 * L * l * (1 + 0.25 * (d >= 5)) + r.normal(0, 4, n)
s = lambda m, A: cross_val_score(m, A, t, cv=5, scoring="r2").mean()
B = np.c_[L, l, d]
M = np.c_[L * l, d >= 5, L * l * (d >= 5)]
print("Temps de ménage d'une pièce : longueur, largeur, jour de la semaine")
print(f"  régression linéaire, colonnes brutes            R2 = {s(RidgeCV(), B):.3f}")
print(
    f"  forêt aléatoire, colonnes brutes                R2 = {s(RandomForestRegressor(200, n_jobs=2, random_state=0), B):.3f}"
)
print(f"  régression linéaire, avec SURFACE et week-end   R2 = {s(RidgeCV(), M):.3f}\n")
X = np.c_[M, r.normal(size=(n, 40))]
k = lambda *p: s(make_pipeline(StandardScaler(), *p, KNeighborsRegressor(10)), X)
print("On ajoute 40 colonnes de bruit. Dix voisins :")
print(f"  tout garder                     R2 = {k():.2f}")
print(
    f"  garder ce que le Lasso retient  R2 = {k(SelectFromModel(LassoCV(cv=5), threshold=.5)):.2f}"
)
i = mutual_info_regression(X, t, random_state=0)
print(
    "\nInformation mutuelle, cinq premières colonnes :",
    [f"n°{j}: {i[j]:.2f}" for j in np.argsort(i)[::-1][:5]],
)
z = make_pipeline(StandardScaler(), LassoCV(cv=5)).fit(X, t)[-1].coef_
print(f"Le Lasso met {np.sum(z == 0)} coefficients sur {len(z)} exactement à zéro.")
