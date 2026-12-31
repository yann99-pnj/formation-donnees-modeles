"""64 pixels vers 2 : trois cartes du même pays."""

import numpy as np
import time
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import umap
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA, NMF
from sklearn.manifold import TSNE
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

X, y = load_digits(return_X_y=True)
P = PCA().fit(X)
v = np.cumsum(P.explained_variance_ratio_)
print(
    "Part de l'information gardée par l'ACP :",
    "   ".join(f"{k} axes: {100*v[k-1]:.0f} %" for k in (2, 5, 10, 20, 30)),
)
s = lambda Z: 100 * cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean()
print(
    "Et ce que cinq voisins en font :   ",
    "   ".join(f"{k} axes: {s(P.transform(X)[:, :k]):.1f} %" for k in (2, 5, 10, 20, 30)),
    f"  64 pixels: {s(X):.1f} %\n",
)
fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
print("carte à 2 dimensions   chiffres bien rangés   temps")
for q, (n, m) in zip(
    ax,
    (
        ("ACP", PCA(2)),
        ("t-SNE", TSNE(2, random_state=0, init="pca")),
        ("UMAP", umap.UMAP(random_state=0)),
    ),
):
    d = time.time()
    Z = m.fit_transform(X)
    d = time.time() - d
    print(f"{n:22s} {s(Z):12.1f} % {d:15.1f} s")
    q.scatter(*Z.T, c=y, cmap="tab10", s=5)
    q.set_title(n, fontsize=13)
    q.set_xticks([])
    q.set_yticks([])
    for k in range(10):
        q.text(
            *np.median(Z[y == k], 0),
            str(k),
            fontsize=13,
            weight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="circle", fc="white", ec="none", alpha=0.8),
        )
plt.tight_layout()
plt.savefig("cartes.webp", dpi=95)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

B = np.random.default_rng(0).normal(size=(600, 50))
Z = TSNE(2, perplexity=5, random_state=0).fit_transform(B)
g = lambda A: silhouette_score(A, KMeans(12, n_init=5, random_state=0).fit_predict(A))
print(
    f"\nPrudence, du bruit pur sans aucun groupe. Netteté des « groupes » (0 à 1) : {g(B):.2f} dans les données, {g(Z):.2f} sur la carte t-SNE."
)
