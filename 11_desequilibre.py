"""2 pannes sur 100. Dire « jamais de panne » donne 98 % : bravo, et inutile."""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    average_precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split, cross_val_predict
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

X, y = make_classification(
    20000,
    12,
    n_informative=6,
    n_redundant=2,
    weights=[0.98],
    class_sep=1.1,
    flip_y=0.004,
    random_state=3,
)
A, T, a, t = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
C = (
    lambda p: 50 * ((t == 1) & (p == 0)).sum() + 1 * ((t == 0) & (p == 1)).sum()
)  # une panne ratée coûte 50, une visite inutile 1


def ligne(n, q, s=0.5):
    p = (q > s).astype(int)
    print(
        f"{n:32s} {100*accuracy_score(t, p):7.1f} % {100*recall_score(t, p):8.0f} % {100*precision_score(t, p, zero_division=0):8.0f} % {average_precision_score(t, q):7.2f} {roc_auc_score(t, q) if np.ptp(q) else .5:6.2f} {C(p):7d}"
    )


print(
    f"{t.sum()} pannes sur {len(t)} machines\n\nméthode                          exactitude   rappel   précision   AP    AUC    coût"
)
ligne("toujours « pas de panne »", np.zeros(len(t)))
m = lambda **k: LogisticRegression(max_iter=1000, **k)
f = m().fit(A, a)
q = f.predict_proba(T)[:, 1]
ligne("rien de spécial", q)
ligne("classes pondérées", m(class_weight="balanced").fit(A, a).predict_proba(T)[:, 1])
for n, S in (
    ("copier les pannes", RandomOverSampler(random_state=0)),
    ("SMOTE : pannes inventées", SMOTE(random_state=0)),
    ("jeter des non-pannes", RandomUnderSampler(random_state=0)),
):
    ligne(n, m().fit(*S.fit_resample(A, a)).predict_proba(T)[:, 1])
v = cross_val_predict(m(), A, a, cv=5, method="predict_proba")[:, 1]
S = np.linspace(0.005, 0.6, 200)
s = S[np.argmin([50 * ((a == 1) & (v <= x)).sum() + ((a == 0) & (v > x)).sum() for x in S])]
ligne(f"rien, mais seuil à {s:.2f}", q, s)
print(f"\nSeuil théorique : 1 / (1 + 50) = {1/51:.3f}")
