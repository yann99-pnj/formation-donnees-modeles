"""Ouvrir la boîte : qu'est-ce qui compte, dans quel sens, pour cette voiture-là ?"""

import numpy as np
import shap
import warnings

warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.pipeline import make_pipeline
from jeu import *

X, T, y, t = annonces()
m = make_pipeline(preparation(), HistGradientBoostingRegressor(random_state=0)).fit(X, y)
I = permutation_importance(
    m, T, t, n_repeats=10, random_state=0, scoring="neg_mean_absolute_error"
)
print("Importance par mélange : de combien l'erreur grandit si on brouille la colonne")
for i in np.argsort(-I.importances_mean):
    print(f"  {X.columns[i]:11s} {100*I.importances_mean[i]:6.2f} points")
P = partial_dependence(m, T, ["age"], grid_resolution=8)
print(
    "\nEffet de l'âge, le reste inchangé :",
    "  ".join(
        f"{a:.0f} ans: {np.exp(v)/1000:.0f}k"
        for a, v in zip(P["grid_values"][0], P["average"][0])
    ),
)
Q = m[0].transform(T)
S = shap.TreeExplainer(m[-1])
i = 5
e = S.shap_values(Q)[i]
N = [n.split("__")[1] for n in m[0].get_feature_names_out()]
F = {
    c: sum(
        v
        for n, v in zip(N, e)
        if n == c
        or n.startswith(c + "_")
        and not (c == "km" and n.startswith("km_par"))
        or n == "missingindicator_" + c
    )
    for c in X.columns
}
b = np.ravel(S.expected_value)[0]
print(
    f"\nUne voiture précise : {T.iloc[i].to_dict()}\n  prix moyen            {np.exp(b):8.0f} DH"
)
for c, v in sorted(F.items(), key=lambda k: -abs(k[1])):
    print(f"  {c:11s} x {np.exp(v):.2f}")
print(
    f"  prix prédit           {np.exp(b+sum(F.values())):8.0f} DH   (affiché : {np.exp(t.iloc[i]):.0f})"
)
r = np.random.default_rng(0)
n = 1500
u = r.normal(size=n)
Z = np.c_[u, r.integers(0, 1000, n)]
z = (u + r.normal(0, 1.2, n) > 0).astype(int)
f = RandomForestClassifier(300, random_state=0, n_jobs=2).fit(Z[:1000], z[:1000])
print(
    f"\nPiège : l'importance « native » d'une forêt donne {100*f.feature_importances_[1]:.0f} % à un numéro de dossier tiré au hasard. Par mélange sur l'examen : {100*permutation_importance(f, Z[1000:], z[1000:], n_repeats=20, random_state=0).importances_mean[1]:.1f} point."
)
