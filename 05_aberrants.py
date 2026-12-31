"""Erreur ou rareté ? Quatre détecteurs, et le jugement humain."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

x = np.array([82, 85, 79, 88, 91, 84, 86, 80, 83, 950.0])
m, s = x.mean(), x.std(ddof=1)
q1, q3 = np.percentile(x, [25, 75])
med = np.median(x)
mad = 1.4826 * np.median(abs(x - med))
print("Dix prix, en milliers :", x.astype(int))
print(
    f"  règle des 3 écarts-types : note de 950 = {(950-m)/s:.1f}  -> {'repéré' if (950-m)/s > 3 else 'NON repéré : il gonfle lui-même l’écart-type'}"
)
print(f"  écarts interquartiles    : limite haute {q3+1.5*(q3-q1):.0f} -> repéré")
print(f"  médiane et MAD           : note {(950-med)/mad:.0f} -> repéré\n")
r = np.random.default_rng(0)
n = 1500
age = r.uniform(0, 18, n)
prix = 210 * np.exp(-0.12 * age) * np.exp(r.normal(0, 0.1, n))
i = r.choice(n, 60, False)
vrai = np.zeros(n, bool)
vrai[i] = True
prix[i] = r.uniform(20, 220, 60)
garde = abs(np.log(prix[i] / (210 * np.exp(-0.12 * age[i])))) > 0.5
vrai[i[~garde]] = (
    False  # une vieille voiture au prix d'une neuve : chaque nombre est normal, le couple ne l'est pas
)
z = lambda v: (v - v.mean()) / v.std()
X = np.c_[z(age), z(np.log(prix))]


def note(nom, f):
    print(
        f"  {nom:38s} trouvés {100*(f & vrai).sum()/vrai.sum():3.0f} %   fausses alertes {(f & ~vrai).sum():3d}"
    )


print(f"{vrai.sum()} couples âge-prix impossibles sur {n}, cachés parmi des valeurs normales :")
b = lambda v: (v < np.percentile(v, 25) - 1.5 * np.subtract(*np.percentile(v, [75, 25]))) | (
    v > np.percentile(v, 75) + 1.5 * np.subtract(*np.percentile(v, [75, 25]))
)
note("chaque colonne seule (interquartile)", b(age) | b(prix))
note(
    "Isolation Forest",
    IsolationForest(n_estimators=300, contamination=0.03, random_state=0).fit_predict(X) < 0,
)
note(
    "facteur local (LOF)",
    LocalOutlierFactor(n_neighbors=20, contamination=0.03).fit_predict(X) < 0,
)
p = np.polyfit(age, np.log(prix), 1)
e = np.log(prix) - np.polyval(p, age)
note(
    "écart à un modèle simple, puis MAD",
    abs(e - np.median(e)) > 3.5 * 1.4826 * np.median(abs(e - np.median(e))),
)
