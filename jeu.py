"""Les annonces propres, prêtes à apprendre. Et le découpage, toujours le même."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from nettoyage import nettoie

NUM, CAT = ["age", "km", "puissance", "km_par_an"], ["marque", "ville", "carburant", "boite"]


def variables(D):
    X = D.copy()
    X["age"] = X.date.dt.year - X.annee
    X["km_par_an"] = X.km / (X.age + 1)
    return X[NUM + CAT]


def annonces(chemin="annonces_sales.csv"):
    """Apprentissage : janvier à août. Examen : les mois suivants, jamais vus."""
    D = nettoie(pd.read_csv(chemin))
    t = D.date >= "2026-09-01"
    X, y = variables(D), np.log(D.prix.astype(float))
    return X[~t], X[t], y[~t], y[t]


def preparation():
    return ColumnTransformer(
        [
            (
                "nombres",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                NUM,
            ),
            (
                "mots",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="?"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                CAT,
            ),
        ]
    )


def erreur(y, p):
    return 100 * np.mean(np.abs(np.exp(p) - np.exp(y)) / np.exp(y))  # écart moyen, en % du prix
