"""Faire voter, ou apprendre à qui faire confiance."""

import numpy as np
import warnings

warnings.filterwarnings("ignore")
from sklearn.datasets import make_classification
from sklearn.ensemble import (
    VotingClassifier,
    StackingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

E = [
    ("logistique", make_pipeline(StandardScaler(), LogisticRegression())),
    ("voisins", make_pipeline(StandardScaler(), KNeighborsClassifier(15))),
    ("svm", make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))),
    ("arbres", ExtraTreesClassifier(200, n_jobs=2, random_state=0)),
    ("boosting", HistGradientBoostingClassifier(random_state=0)),
    ("bayes", GaussianNB()),
]
R = {}
for g in range(5):
    X, y = make_classification(
        4000,
        20,
        n_informative=9,
        n_redundant=3,
        n_clusters_per_class=3,
        class_sep=0.9,
        flip_y=0.05,
        random_state=g,
    )
    A, T, a, t = train_test_split(X, y, test_size=0.6, random_state=0)
    for n, m in E + [
        ("vote à la majorité", VotingClassifier(E)),
        ("moyenne des probabilités", VotingClassifier(E, voting="soft")),
        ("empilement (stacking)", StackingClassifier(E, LogisticRegression(), cv=5)),
    ]:
        R.setdefault(n, []).append(100 * m.fit(A, a).score(T, t))
print("Cinq problèmes tirés au hasard, 1 600 lignes pour apprendre, 2 400 pour noter\n")
for n, v in R.items():
    print(f"{n:26s} {np.mean(v):5.1f} %   " + " ".join(f"{x:.1f}" for x in v))
