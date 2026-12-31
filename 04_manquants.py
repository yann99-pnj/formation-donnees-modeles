"""Remplir un trou, c'est inventer. Quelle invention fait le moins de dégâts ?"""

import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.ensemble import ExtraTreesRegressor
from nettoyage import nettoie
from fabrique import verite

D = nettoie(pd.read_csv("annonces_sales.csv"))
D = D[D.id <= 6000]
V = verite().set_index("id").loc[D.id]
age = 2026 - D.annee
print("Part de kilométrages absents selon l'âge :")
print(
    "  "
    + "   ".join(
        f"{a}-{b} ans : {100*D.km[(age >= a) & (age <= b)].isna().mean():.0f} %"
        for a, b in ((0, 3), (4, 8), (9, 13), (14, 20))
    )
)
print(
    f"\nKilométrage moyen : connu {D.km.mean():.0f}, réel de tous {V.km.mean():.0f}, réel des absents {V.km[D.km.isna().values].mean():.0f}\n"
)
X = pd.DataFrame(
    {"annee": D.annee, "km": D.km, "puissance": D.puissance, "logprix": np.log(D.prix)}
)
trou = D.km.isna().values
vrai = V.km.values
M = {
    "moyenne": SimpleImputer(),
    "médiane": SimpleImputer(strategy="median"),
    "5 voisins": None,
    "itératif, linéaire": IterativeImputer(random_state=0),
    "itératif, arbres": IterativeImputer(
        ExtraTreesRegressor(60, min_samples_leaf=4, n_jobs=2, random_state=0),
        max_iter=4,
        random_state=0,
    ),
}
print("méthode               erreur sur les trous   moyenne obtenue   écart-type obtenu")
for n, m in M.items():
    if n == "5 voisins":
        s = X.std()
        Y = KNNImputer(n_neighbors=5).fit_transform(X / s) * s.values
    else:
        Y = m.fit_transform(X)
    k = Y[:, 1]
    print(f"{n:20s} {np.abs(k-vrai)[trou].mean():14.0f} km {k.mean():16.0f} {k.std():17.0f}")
print(f"{'la vérité':20s} {0:14d} km {vrai.mean():16.0f} {vrai.std():17.0f}")
