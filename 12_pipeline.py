"""Ce que chaque étape de nettoyage rapporte, mesuré sur les mêmes voitures d'examen."""

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from nettoyage import *
from jeu import *
from fabrique import verite

B = pd.read_csv("annonces_sales.csv")
V = verite().set_index("id")
exam = V[V.date >= "2026-09-01"]
XT, yT = variables(exam.reset_index()), np.log(exam.prix)  # l'examen : la vérité, propre


def essaie(nom, D):
    D = D.dropna(subset=["prix"])
    D = D[(D.prix > 0) & (D.date < "2026-09-01")]
    X, y = variables(D), np.log(D.prix.astype(float))
    e = [
        erreur(yT, make_pipeline(preparation(), m).fit(X, y).predict(XT))
        for m in (
            RidgeCV(np.logspace(-2, 3, 12)),
            HistGradientBoostingRegressor(random_state=0),
        )
    ]
    print(f"{nom:44s} {len(D):5d} {e[0]:9.1f} % {e[1]:9.1f} %")


brut = B.copy()
brut["prix"] = pd.to_numeric(brut.prix, errors="coerce")
brut["km"] = pd.to_numeric(brut.km, errors="coerce")
brut["date"] = pd.to_datetime(brut.date, errors="coerce")
brut = brut.dropna(subset=["date"])
print(
    "données d'entraînement                       lignes    linéaire   boosting   (erreur moyenne sur le prix)"
)
essaie("brutes : on jette ce qui ne se lit pas", brut)
T = types(B)
essaie("types et unités corrigés", T)
essaie("+ doublons enlevés", doublons(T))
P = nettoie(B)
essaie("+ valeurs impossibles traitées", P)
essaie("la vérité, sans une faute", V.reset_index())
X, _, y, _ = annonces()
m = make_pipeline(preparation(), HistGradientBoostingRegressor(random_state=0)).fit(X, y)
joblib.dump(m, "/tmp/modele.joblib")
n = pd.DataFrame(
    [
        dict(
            age=5,
            km=70000,
            puissance=np.nan,
            km_par_an=70000 / 6,
            marque="Nomad",
            ville="Tétouan",
            carburant="diesel",
            boite="manuelle",
        )
    ]
)
print(
    f"\nUne annonce incomplète, d'une ville jamais vue : {np.exp(joblib.load('/tmp/modele.joblib').predict(n)[0]):.0f} DH. Le pipeline ne tombe pas en panne."
)
