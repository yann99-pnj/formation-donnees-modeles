"""La bonne mesure, son incertitude, et ce que la courbe d'apprentissage conseille."""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    matthews_corrcoef,
    balanced_accuracy_score,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    cross_val_predict,
    cross_val_score,
    RepeatedStratifiedKFold,
    learning_curve,
    StratifiedKFold,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y
m = make_pipeline(StandardScaler(), LogisticRegression())
q = cross_val_predict(m, X, y, cv=5, method="predict_proba")[:, 1]
p = q > 0.5
(vn, fp), (fn, vp) = confusion_matrix(y, p)
print(
    f"Tumeurs. 1 = maligne ({y.sum()} sur {len(y)})\n                 dit bénigne   dit maligne\nest bénigne   {vn:12d} {fp:13d}\nest maligne   {fn:12d} {vp:13d}\n"
)
for n, v in (
    ("exactitude", (p == y).mean()),
    ("rappel : malignes trouvées", recall_score(y, p)),
    ("précision : alertes justes", precision_score(y, p)),
    ("F1", f1_score(y, p)),
    ("exactitude équilibrée", balanced_accuracy_score(y, p)),
    ("corrélation de Matthews", matthews_corrcoef(y, p)),
    ("aire ROC", roc_auc_score(y, q)),
    ("précision moyenne (AP)", average_precision_score(y, q)),
    ("perte logarithmique (bas = bien)", log_loss(y, q)),
    ("Brier (bas = bien)", brier_score_loss(y, q)),
):
    print(f"  {n:34s} {v:.3f}")
s = lambda m: cross_val_score(
    m,
    X,
    y,
    cv=RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=0),
    scoring="roc_auc",
    n_jobs=2,
)
a = s(m)
b = s(make_pipeline(StandardScaler(), SVC()))
print(
    f"\nLogistique {a.mean():.4f}, SVM {b.mean():.4f}. L'écart, {a.mean()-b.mean():+.4f}, varie de ±{(a-b).std():.4f} d'un découpage à l'autre : égalité."
)
t = np.array([100, 120, 80, 95.0])
u = np.array([102, 118, 83, 45.0])
print(
    f"\nQuatre prix, dont un raté de 50 : erreur moyenne {mean_absolute_error(t, u):.1f}, quadratique {root_mean_squared_error(t, u):.1f}, R2 {r2_score(t, u):.2f}"
)
X, y = load_digits(return_X_y=True)
print(
    "\nCourbes d'apprentissage   " + "   ".join(f"{n:4d} images" for n in (100, 300, 700, 1400))
)
for n, m in (
    ("arbre, profondeur 3", DecisionTreeClassifier(max_depth=3, random_state=0)),
    ("SVM", SVC()),
):
    _, A, V = learning_curve(
        m,
        X,
        y,
        train_sizes=[100, 300, 700, 1400],
        cv=StratifiedKFold(5, shuffle=True, random_state=0),
    )
    print(
        f"  {n:22s} "
        + "   ".join(f"{100*i:.0f} / {100*j:.0f} %" for i, j in zip(A.mean(1), V.mean(1)))
    )
