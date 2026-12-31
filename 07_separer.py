"""La fuite : quand l'examen se glisse dans les révisions. Trois façons de se tromper."""

import numpy as np
from sklearn.model_selection import cross_val_score, KFold, GroupKFold, TimeSeriesSplit
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import make_pipeline

r = np.random.default_rng(0)
X, y = r.normal(size=(100, 5000)), r.integers(0, 2, 100)
m = LogisticRegression(max_iter=2000)
print("1. Du bruit pur : 100 lignes, 5 000 colonnes, réponse tirée à pile ou face")
print(
    f"   choisir 20 colonnes PUIS valider     {100*cross_val_score(m, SelectKBest(f_classif, k=20).fit_transform(X, y), y, cv=5).mean():.0f} % (illusion)"
)
print(
    f"   choisir À L'INTÉRIEUR de la validation {100*cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), m), X, y, cv=5).mean():.0f} % (vérité)\n"
)
P = 40
g = np.repeat(np.arange(P), 25)
pers = r.normal(size=(P, 8))
X = pers[g] + r.normal(0, 0.35, (P * 25, 8))
y = (r.random(P) < 0.5).astype(int)[g]
k = KNeighborsClassifier(5)
print("2. Quarante personnes, 25 mesures chacune. Une maladie sans aucun lien avec les mesures")
print(
    f"   mélange de toutes les lignes         {100*cross_val_score(k, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean():.0f} % (il reconnaît les gens)"
)
print(
    f"   personnes entières mises de côté     {100*cross_val_score(k, X, y, cv=GroupKFold(5), groups=g).mean():.0f} % (vérité)\n"
)
n = 1200
t = np.arange(n)
s = np.cumsum(r.normal(0, 1, n)) + 20 * np.sin(t / 60)
X = np.c_[t, np.sin(t / 60), np.cos(t / 60)]
f = RandomForestRegressor(100, n_jobs=2, random_state=0)
e = lambda cv: -cross_val_score(f, X, s, cv=cv, scoring="neg_mean_absolute_error").mean()
print("3. Une mesure qui dérive dans le temps")
print(
    f"   jours mélangés                       erreur {e(KFold(5, shuffle=True, random_state=0)):.1f} (il connaît demain)"
)
print(f"   passé pour apprendre, futur pour noter erreur {e(TimeSeriesSplit(5)):.1f} (vérité)")
