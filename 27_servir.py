"""Le modèle est en service. Le monde, lui, continue de bouger."""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from jeu import *
from fabrique import verite


def psi(a, b, k=10):
    """Indice de stabilité : à quel point la distribution a changé. Sous 0,1 : stable. Au-dessus de 0,25 : alerte."""
    c = np.quantile(a, np.linspace(0, 1, k + 1)[1:-1])
    p, q = [
        np.clip(np.bincount(np.searchsorted(c, x), minlength=k) / len(x), 1e-4, None)
        for x in (a, b)
    ]
    return ((q - p) * np.log(q / p)).sum()


def verifie(X):
    P = [f"colonne absente : {c}" for c in NUM + CAT if c not in X]
    P += (
        []
        if P
        else [
            f"{n} valeur(s) hors limites dans {c}"
            for c, (l, h) in dict(age=(0, 40), km=(0, 9e5), puissance=(3, 60)).items()
            if (n := int(((X[c] < l) | (X[c] > h)).sum()))
        ]
    )
    return P or ["conforme"]


X, T, y, t = annonces()
m = make_pipeline(preparation(), HistGradientBoostingRegressor(random_state=0)).fit(X, y)
joblib.dump(
    dict(
        modele=m, version="2026-09", colonnes=NUM + CAT, erreur_attendue=erreur(t, m.predict(T))
    ),
    "/tmp/m.joblib",
    compress=3,
)
S = joblib.load("/tmp/m.joblib")
print(
    f"Modèle {S['version']}, {os.path.getsize('/tmp/m.joblib')/1024:.0f} Ko, erreur attendue {S['erreur_attendue']:.1f} %\n"
)
f = T.copy()
f.iloc[0, 0] = -3
print("Contrôle à l'entrée :", verifie(T), verifie(f), verifie(T.drop(columns="km")), "\n")
r = np.random.default_rng(0)
print(
    "mois   PSI âge   PSI km   erreur   (à partir du 4e mois, les prix montent de 4 % par mois ; au 6e, arrivent des voitures plus vieilles)"
)
for k in range(1, 9):
    V = verite(900, 100 + k)
    V = V[V.annee < 2019] if k >= 6 else V
    Z = variables(V)
    p = np.log(V.prix * (1.04 ** max(0, k - 3)))
    e = erreur(p, S["modele"].predict(Z))
    a = psi(X.age.dropna(), Z.age)
    print(
        f"{k:3d} {a:9.2f} {psi(X.km.dropna(), Z.km):8.2f} {e:8.1f} %   {'ALERTE erreur' if e > 1.4*S['erreur_attendue'] else ''} {'ALERTE données' if a > .25 else ''}"
    )
