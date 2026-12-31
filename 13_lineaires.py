"""Une somme pondérée, et cinq façons de la discipliner."""

import numpy as np
from sklearn.linear_model import (
    LinearRegression,
    RidgeCV,
    LassoCV,
    ElasticNetCV,
    HuberRegressor,
    PoissonRegressor,
    LogisticRegression,
)

r = np.random.default_rng(2)
w = np.r_[3, -2, 1.5, np.zeros(37)]


def jeu(n):
    Z = r.normal(size=(n, 40))
    Z[:, 3] = Z[:, 0] + r.normal(0, 0.1, n)
    return Z, Z @ w + r.normal(0, 2, n)


(A, a), (T, t) = jeu(60), jeu(5000)
print(
    "60 lignes, 40 colonnes dont 3 utiles. La 4e copie presque la 1re.\n\nméthode              erreur d'examen   coef. 1   coef. 4   coefficients nuls"
)
for n, m in (
    ("moindres carrés", LinearRegression()),
    ("Ridge (L2)", RidgeCV(np.logspace(-2, 4, 40))),
    ("Lasso (L1)", LassoCV(cv=5, max_iter=20000)),
    ("ElasticNet", ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=5, max_iter=20000)),
):
    m.fit(A, a)
    print(
        f"{n:20s} {np.sqrt(np.mean((m.predict(T)-t)**2)):12.2f} {m.coef_[0]:12.2f} {m.coef_[3]:9.2f} {np.sum(abs(m.coef_) < 1e-8):12d}"
    )
print("(erreur minimale possible : 2.00)\n")
x = r.uniform(0, 10, 50)
y = 2 * x + 1 + r.normal(0, 0.6, 50)
y[x > 9] = -30
print(
    "Vraie pente 2, quelques capteurs en panne :",
    f"moindres carrés {LinearRegression().fit(x[:, None], y).coef_[0]:.2f}, Huber {HuberRegressor(max_iter=1000).fit(x[:, None], y).coef_[0]:.2f}",
)
h = r.uniform(0, 10, 400)
c = r.poisson(np.exp(0.35 * h - 1))
L = LinearRegression().fit(h[:, None], c)
P = PoissonRegressor(alpha=0).fit(h[:, None], c)
print(
    f"\nCompter des appels par heure. À 0,5 : droite {L.predict([[.5]])[0]:.1f} appel (impossible), Poisson {P.predict([[.5]])[0]:.1f}. Coefficient {P.coef_[0]:.2f}, vrai 0.35"
)
n = 4000
age, km = r.uniform(0, 15, n), r.uniform(0, 1, n)
p = 1 / (1 + np.exp(-(-2 + 0.3 * age)))
m = LogisticRegression(C=1e6).fit(age[:, None], r.random(n) < p)
print(
    f"\nLogistique : chaque année multiplie les chances de panne par {np.exp(m.coef_[0, 0]):.2f} (vrai : {np.exp(.3):.2f})"
)
