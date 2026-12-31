"""Cinq façons de former des groupes, quatre paysages. Aucune ne gagne partout."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, HDBSCAN
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

n = 500
B, b = make_blobs(n, centers=3, cluster_std=0.8, random_state=8)
M, m = make_moons(n, noise=0.06, random_state=0)
E = make_blobs(n, centers=3, random_state=170)
D = make_blobs(
    [250, 200, 50],
    centers=[[0, 0], [6, 0], [3, 5]],
    cluster_std=[0.3, 1.4, 0.3],
    random_state=1,
)
J = {
    "trois tas": (B, b, 3),
    "croissants": (M, m, 2),
    "étirés": (E[0] @ [[0.6, -0.6], [-0.4, 0.8]], E[1], 3),
    "densités": (*D, 3),
}
z = lambda X: (X - X.mean(0)) / X.std(0)
A = {
    "K-Means": lambda k: KMeans(k, n_init=10, random_state=0),
    "mélange gaussien": lambda k: GaussianMixture(k, n_init=5, random_state=0),
    "hiérarchique": lambda k: AgglomerativeClustering(k),
    "DBSCAN": lambda k: DBSCAN(eps=0.2, min_samples=5),
    "HDBSCAN": lambda k: HDBSCAN(min_cluster_size=25, copy=True),
}
print(
    "Accord avec les vrais groupes (1 = parfait, 0 = hasard)\n"
    + " " * 18
    + "".join(f"{j:>13s}" for j in J)
)
fig, ax = plt.subplots(4, 5, figsize=(10, 7.6))
C = np.array(["#c2410c", "#1d6f8c", "#5b7c2a", "#7b4fa3", "#b8860b", "#444"])
for c, (na, f) in enumerate(A.items()):
    s = []
    for l, (nj, (X, y, k)) in enumerate(J.items()):
        X = z(X)
        g = f(k).fit_predict(X)
        s.append(adjusted_rand_score(y, g))
        q = ax[l, c]
        q.scatter(*X.T, s=4, c=np.where(g < 0, "#bbb", C[g % 6]))
        q.set_xticks([])
        q.set_yticks([])
        q.set_xlabel(f"{s[-1]:.2f}".replace(".", ","), fontsize=9)
        if l == 0:
            q.set_title(na, fontsize=11)
        if c == 0:
            q.set_ylabel(nj, fontsize=11)
    print(f"{na:18s}" + "".join(f"{v:13.2f}" for v in s))
plt.tight_layout()
plt.savefig("groupes.webp", dpi=95)
X = z(B)
print("\nCombien de groupes dans « trois tas » ?")
print(
    "  silhouette : "
    + "   ".join(
        f"{k}: {silhouette_score(X, KMeans(k, n_init=10, random_state=0).fit_predict(X)):.2f}"
        for k in range(2, 7)
    )
)
print(
    "  BIC du mélange (plus bas = mieux) : "
    + "   ".join(
        f"{k}: {GaussianMixture(k, n_init=5, random_state=0).fit(X).bic(X):.0f}"
        for k in range(1, 6)
    )
)
