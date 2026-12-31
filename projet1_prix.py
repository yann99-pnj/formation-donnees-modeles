"""Projet 1 : du fichier sale à une estimation de prix, avec le journal de tout ce qui a été changé."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import make_pipeline
from nettoyage import *
from jeu import *

B = pd.read_csv("annonces_sales.csv")
J = []
note = lambda e, a, d: J.append((e, len(a), len(d), int(d.isna().sum().sum())))
T1 = types(B)
note("types, unités, noms", B, T1)
T2 = doublons(T1)
note("doublons", T1, T2)
T3 = impossibles(T2).reset_index(drop=True)
note("valeurs impossibles", T2, T3)
T3.to_csv("annonces_propres.csv", index=False)
print("JOURNAL\nétape                    lignes avant   après   cases vides")
for e, a, b, c in J:
    print(f"{e:24s} {a:12d} {b:7d} {c:13d}")
print("\nCONTRÔLES")
C = {
    "prix entre 5 000 et 700 000": T3.prix.between(5e3, 7e5).all(),
    "six villes, cinq marques": T3.ville.nunique() == 6 and T3.marque.nunique() == 5,
    "aucune annonce en double": not T3.id.duplicated().any(),
    "aucune date manquante": T3.date.notna().all(),
    "année de fabrication avant l'annonce": (
        T3.annee.dropna() <= T3.date.dt.year[T3.annee.notna()]
    ).all(),
}
for n, v in C.items():
    print(f"  [{'ok' if v else 'ÉCHEC'}] {n}")
    assert v, n
X, T, y, t = annonces()
print(f"\nMODÈLES, choisis par validation sur {len(X)} annonces de janvier à août")
M = {
    "référence : prix médian par marque": None,
    "régression Ridge": RidgeCV(np.logspace(-2, 3, 20)),
    "boosting": HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=8, l2_regularization=2, random_state=0
    ),
}
S = {}
for n, m in M.items():
    if m is None:
        q = y.groupby(X.marque).median()
        print(f"  {n:38s} {erreur(y, X.marque.map(q)):5.1f} %")
        continue
    s = cross_val_score(
        make_pipeline(preparation(), m),
        X,
        y,
        cv=KFold(5, shuffle=True, random_state=0),
        scoring=lambda e, A, b: -erreur(b, e.predict(A)),
    )
    S[n] = -s.mean()
    print(f"  {n:38s} {-s.mean():5.1f} % ± {s.std():.1f}")
g = min(S, key=S.get)
m = make_pipeline(preparation(), M[g]).fit(X, y)
p = m.predict(T)
print(
    f"\nEXAMEN, une seule fois, sur {len(T)} annonces de septembre à novembre\n  {g} : {erreur(t, p):.1f} % d'erreur moyenne ; la moitié des estimations à moins de {100*np.median(abs(np.exp(p-t)-1)):.1f} %"
)
k = np.quantile(abs(y - m.predict(X)), 0.9)
print(
    f"  fourchette à ±{100*(np.exp(k)-1):.0f} % : contient le vrai prix {100*(abs(t-p) <= k).mean():.0f} fois sur 100"
)
e = abs(np.exp(p - t) - 1)
print(
    "  erreur médiane selon les données :",
    f"kilométrage connu {100*np.median(e[T.km.notna()]):.1f} %, absent {100*np.median(e[T.km.isna()]):.1f} %",
)
fig, a = plt.subplots(1, 2, figsize=(10, 4.3))
N = pd.to_numeric(B.prix, errors="coerce")
a[0].scatter(B.annee, N, s=5, alpha=0.35, color="#c2410c")
a[0].set_title(f"Fichier brut : {N.isna().sum()} prix illisibles", loc="left")
a[0].set_xlabel("année de la voiture")
a[0].set_ylabel("prix (DH)")
a[1].scatter(np.exp(t) / 1000, np.exp(p) / 1000, s=6, alpha=0.4, color="#1d6f8c")
a[1].plot([5, 400], [5, 400], color="#555", lw=1)
a[1].set_xlim(0, 400)
a[1].set_ylim(0, 400)
a[1].set_title(f"À la fin : {erreur(t, p):.1f} % d'erreur".replace(".", ","), loc="left")
a[1].set_xlabel("vrai prix (milliers de DH)")
a[1].set_ylabel("prix estimé")
for x in a:
    x.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("prix.webp", dpi=100)
