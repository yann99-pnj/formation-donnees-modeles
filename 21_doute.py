"""Un nombre ne suffit pas : « 85 000 DH, à combien près ? » Trois réponses."""

import numpy as np
import warnings

warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor as H
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import make_classification
from jeu import *

r = np.random.default_rng(0)
x = np.sort(np.r_[r.uniform(0, 4, 12), r.uniform(7, 10, 8)])[:, None]
g = GaussianProcessRegressor(
    C(1) * RBF(1) + WhiteKernel(0.01), normalize_y=True, random_state=0
).fit(x, np.sin(x[:, 0]) + r.normal(0, 0.1, 20))
print("Processus gaussien : il sait où il ne sait pas")
for v, n in ((2.0, "au milieu des mesures"), (5.5, "dans un trou"), (12.0, "au-delà")):
    for p, s in [g.predict([[v]], return_std=True)]:
        print(
            f"  x = {v:4.1f} ({n:22s}) prédit {p[0]:5.2f} ± {1.96*s[0]:.2f}   vrai {np.sin(v):5.2f}"
        )
X, T, y, t = annonces()
n = int(0.75 * len(X))
i = r.permutation(len(X))
A, V = i[:n], i[n:]
m = make_pipeline(preparation(), H(max_iter=150, random_state=0)).fit(X.iloc[A], y.iloc[A])
Q = [
    make_pipeline(preparation(), H(loss="quantile", quantile=q, max_iter=150, random_state=0))
    .fit(X.iloc[A], y.iloc[A])
    .predict(T)
    for q in (0.05, 0.95)
]
e = np.abs(y.iloc[V] - m.predict(X.iloc[V]))
k = np.quantile(e, 0.9 * (1 + 1 / len(V)))
p = m.predict(T)
print("\nIntervalle promis à 90 % sur le prix          tenu dans     largeur moyenne")
f = lambda n, a, b: print(
    f"  {n:38s} {100*((t >= a) & (t <= b)).mean():9.1f} %   {np.mean(np.exp(b)-np.exp(a)):9.0f} DH"
)
f("deux modèles de quantiles", *Q)
f("méthode conforme", p - k, p + k)
Xc, yc = make_classification(12000, 20, n_informative=5, n_redundant=10, random_state=0)
b = GaussianNB().fit(Xc[:4000], yc[:4000])
c = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(Xc[:4000], yc[:4000])
print("\n« Sûr à 90 % ou plus » : combien de fois a-t-il raison ?")
for n, M in (("Bayes naïf", b), ("Bayes naïf, calibré", c)):
    q = M.predict_proba(Xc[4000:])
    s = q.max(1) >= 0.9
    print(
        f"  {n:22s} annonce {100*q.max(1)[s].mean():.0f} %, a raison {100*(q.argmax(1)[s] == yc[4000:][s]).mean():.0f} %, sur {100*s.mean():.0f} % des cas"
    )
