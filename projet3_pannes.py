"""Projet 3 : prévoir la panne d'une pompe trois jours avant. 120 pompes simulées, un capteur sur chacune, des trous et des pics."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

r = np.random.default_rng(4)
L = []
for p in range(120):
    n = int(r.integers(90, 240))
    casse = r.random() < 0.75
    j = np.arange(n)
    reste = n - 1 - j
    u = r.uniform(0.1, 1) * np.exp(-reste / r.uniform(3, 7)) if casse else np.zeros(n)
    v = r.normal(2, 0.3) + 0.25 * np.sin(2 * np.pi * j / 7) + 2.2 * u + r.normal(0, 0.18, n)
    t = r.normal(55, 4) + 9 * u + 3 * np.sin(2 * np.pi * j / 30) + r.normal(0, 1.2, n)
    d = r.normal(100, 6) - 9 * u + r.normal(0, 1.8, n)
    for a in r.integers(5, n, 2):
        q = slice(a, a + int(r.integers(3, 9)))
        f = r.uniform(0.2, 1.3)
        v[q] += f
        t[q] += 5 * f  # journées chargées : le capteur monte, rien ne casse
    v[r.random(n) < 0.01] = 40
    t[r.random(n) < 0.03] = np.nan
    d[r.random(n) < 0.02] = 0
    L.append(
        pd.DataFrame(
            dict(
                pompe=p,
                jour=j,
                vibration=v,
                temperature=t,
                debit=d,
                bientot=(casse & (reste <= 3)).astype(int),
            )
        )
    )
D = pd.concat(L, ignore_index=True)
print(
    f"{len(D)} journées, {D.pompe.nunique()} pompes, {100*D.bientot.mean():.1f} % de journées « à 3 jours ou moins d'une panne »"
)
print(
    f"À nettoyer : {(D.vibration > 10).sum()} pics électriques, {(D.debit < 1).sum()} débits nuls, {D.temperature.isna().sum()} températures absentes\n"
)
S = D.copy()
S.loc[S.vibration > 10, "vibration"] = np.nan
S.loc[S.debit < 1, "debit"] = np.nan
K = ["vibration", "temperature", "debit"]
G = S.groupby("pompe")
S[K] = G[K].ffill(limit=3)
F = S[K].copy()  # seulement le PASSÉ : jamais d'interpolation avec demain
for k in K:
    m7 = G[k].transform(lambda x: x.rolling(7, min_periods=3).mean())
    F[k + "_ecart"] = S[k] - G[k].transform(lambda x: x.expanding(5).median().shift(3))
    F[k + "_pente"] = m7 - m7.groupby(S.pompe).shift(5)
    F[k + "_agite"] = G[k].transform(lambda x: x.rolling(7, min_periods=3).std())
y, g = D.bientot.values, D.pompe.values
appr = g < 80
cv = GroupKFold(5)
b = lambda: HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=150,
    max_leaf_nodes=8,
    min_samples_leaf=30,
    l2_regularization=5,
    random_state=0,
)
C = {
    "seuil fixe sur la vibration": None,
    "boosting, mesures brutes et sales": D[K],
    "boosting, mesures nettoyées": S[K],
    "logistique, avec historique": F.fillna(0),
    "boosting, avec historique": F,
}
print("méthode (80 pompes, validation par pompe)   précision moyenne")
P = {}
for n, X in C.items():
    q = (
        S.vibration.fillna(2).values
        if X is None
        else np.r_[
            cross_val_predict(
                (
                    b()
                    if "boosting" in n
                    else make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                ),
                X[appr],
                y[appr],
                groups=g[appr],
                cv=cv,
                method="predict_proba",
            )[:, 1],
            np.zeros((~appr).sum()),
        ]
    )
    P[n] = q
    print(f"  {n:40s} {average_precision_score(y[appr], q[appr]):.2f}")


def bilan(q, s, zone):
    """Une panne ratée coûte 20 000 DH, une visite inutile 800. Après une alerte, on n'envoie personne pendant 4 jours."""
    vu = ratee = vaine = 0
    avance = []
    for p in np.unique(g[zone]):
        i = np.flatnonzero(g == p)
        a = np.flatnonzero(q[i] > s)
        k = -9
        ok = False
        for x in a:
            if x - k < 4:
                continue
            k = x
            if y[i][min(len(i) - 1, x + 3) :].any() and y[i][x:].any() and len(i) - 1 - x <= 6:
                ok = True
                avance.append(len(i) - 1 - x)
                break
            vaine += 1
        if y[i].any():
            vu += ok
            ratee += not ok
    return vu, ratee, vaine, 20000 * ratee + 800 * vaine, avance


q = P["boosting, avec historique"]
T = np.r_[np.linspace(0.01, 0.9, 60)]
s = T[np.argmin([bilan(q, x, appr)[3] for x in T])]
m = b().fit(F[appr], y[appr])
e = m.predict_proba(F)[:, 1]
v, ra, va, cout, av = bilan(e, s, ~appr)
N = v + ra
print(
    f"\nExamen, 40 pompes jamais vues, seuil {s:.2f}\n  pannes annoncées {v} sur {N}, en moyenne {np.mean(av):.1f} jours avant\n  visites inutiles {va}\n  coût {cout} DH, contre {20000*N} sans modèle"
)
i = next(
    np.flatnonzero(g == p)
    for p in range(80, 120)
    if y[g == p].any() and (e[g == p] > s).sum() and D.vibration[g == p].max() > 10
)
fig, a = plt.subplots(2, 1, figsize=(9, 4.8), sharex=True, height_ratios=[1.4, 1])
a[0].plot(D.jour[i], D.vibration[i].clip(upper=8), ".", color="#bbb", ms=6)
a[0].plot(D.jour[i], S.vibration[i], color="#1d6f8c", lw=1.6)
a[0].set_ylabel("vibration (mm/s)")
a[0].set_title(
    f"Pompe {g[i[0]]} : en gris le capteur brut, en bleu le signal nettoyé",
    loc="left",
    fontsize=11,
)
a[1].fill_between(D.jour[i], e[i], color="#c2410c", alpha=0.8, step="mid")
a[1].axhline(s, color="#333", ls="--", lw=1)
a[1].axvline(D.jour[i].max(), color="#333")
a[1].set_ylabel("risque")
a[1].set_xlabel("jour (la panne est à droite)")
for x in a:
    x.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("pannes.webp", dpi=100)
