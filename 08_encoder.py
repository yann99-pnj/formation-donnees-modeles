"""Des mots vers des nombres. Et le piège du codage par la réponse."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

print(
    pd.get_dummies(
        pd.DataFrame({"boite": ["auto", "manuelle", "auto"]}), dtype=int
    ).to_string(),
    "\n",
)
r = np.random.default_rng(1)
n, K = 3000, 400
q = r.integers(0, K, n)
effet = r.normal(0, 1, K)
y = effet[q] + r.normal(0, 1, n)
X = pd.DataFrame({"quartier": [f"q{i}" for i in q]})
s = lambda m: cross_val_score(m, X, y, cv=5, scoring="r2").mean()
O = OneHotEncoder(handle_unknown="ignore")
N = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
print(f"{K} quartiers, {n} lignes. Part expliquée (R2), plafond théorique 0.50")
print(f"  numéro arbitraire, modèle linéaire       {s(make_pipeline(N, Ridge())):6.2f}")
print(f"  une colonne par quartier, linéaire       {s(make_pipeline(O, Ridge())):6.2f}")
print(
    f"  moyenne de la réponse, croisée, linéaire {s(make_pipeline(TargetEncoder(target_type='continuous'), Ridge())):6.2f}"
)
print(
    f"  numéro arbitraire, boosting              {s(make_pipeline(N, HistGradientBoostingRegressor(random_state=0))):6.2f}"
)
b = r.normal(size=n)
c = pd.Series(b).groupby(q).transform("mean")
print(
    f"\nLe piège : réponse = pur hasard. La moyenne par quartier, calculée sans précaution, « explique » {100*np.corrcoef(c, b)[0, 1]**2:.0f} % du hasard."
)
h = r.uniform(0, 24, 2000)
z = np.cos((h - 23) / 24 * 2 * np.pi) + r.normal(0, 0.2, 2000)
f = lambda A: cross_val_score(Ridge(), A, z, cv=5, scoring="r2").mean()
print(
    f"\nL'heure : 23 h et 1 h sont voisines. Heure brute, R2 = {f(h[:, None]):.2f} ; sinus et cosinus, R2 = {f(np.c_[np.sin(h/24*2*np.pi), np.cos(h/24*2*np.pi)]):.2f}"
)
