"""Mettre tout le monde à la même échelle : vital pour les uns, inutile pour les autres."""

import numpy as np
import warnings

warnings.filterwarnings("ignore")
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
print(
    f"178 vins, 13 mesures chimiques. La plus petite va de {X[:, 7].min():.1f} à {X[:, 7].max():.1f}, la plus grande de {X[:, 12].min():.0f} à {X[:, 12].max():.0f}.\n"
)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=0)
s = lambda m: 100 * cross_val_score(m, X, y, cv=cv, n_jobs=2).mean()
print("algorithme              brut   standardisé")
for n, m in (
    ("5 plus proches voisins", KNeighborsClassifier()),
    ("SVM, noyau gaussien", SVC()),
    ("régression logistique", LogisticRegression(max_iter=200)),
    ("réseau de neurones", MLPClassifier((30,), max_iter=600, random_state=0)),
    ("arbre de décision", DecisionTreeClassifier(random_state=0)),
    ("forêt aléatoire", RandomForestClassifier(100, random_state=0)),
):
    print(f"{n:22s} {s(m):5.1f} % {s(make_pipeline(StandardScaler(), m)):8.1f} %")
x = np.r_[np.random.default_rng(0).lognormal(3, 0.6, 200), 4000][:, None]
print("\nDeux cents valeurs vers 20, et une à 4 000. Où finissent les 200 ?")
for n, m in (
    ("standardisation", StandardScaler()),
    ("0 à 1", MinMaxScaler()),
    ("robuste (médiane)", RobustScaler()),
    ("Yeo-Johnson", PowerTransformer()),
):
    print(
        f"  {n:18s} de {m.fit_transform(x)[:-1].min():6.2f} à {m.fit_transform(x)[:-1].max():5.2f}, l'aberrante à {m.fit_transform(x)[-1, 0]:.1f}"
    )
