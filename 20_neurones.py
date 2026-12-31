"""Un réseau écrit à la main : aller, erreur, retour. Puis la course des optimiseurs."""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
A, T, a, t = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
U = np.eye(10)[a]


def reseau(
    taille=64,
    optim="adam",
    pas=0.002,
    tours=30,
    l2=0,
    abandon=0,
    normalise=False,
    graine=0,
    n=len(A),
):
    r = np.random.default_rng(graine)
    D = [64, taille, taille, 10]
    W = [r.normal(0, (2 / i) ** 0.5, (i, j)) for i, j in zip(D, D[1:])] + [
        np.zeros(j) for j in D[1:]
    ]
    M, V, k, H = [0 * w for w in W], [0 * w for w in W], 0, []
    for e in range(tours):
        for i in np.array_split(r.permutation(n), max(1, n // 32)):
            h, m = [A[i]], []  # aller
            for c in range(2):
                z = h[-1] @ W[c] + W[3 + c]
                m.append((z > 0) * (r.random(z.shape) > abandon) / (1 - abandon))
                h.append(z * m[-1])
            s = h[2] @ W[2] + W[5]
            p = np.exp(s - s.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            d = (p - U[i]) / len(i)
            G = [None] * 6  # erreur
            for c in (2, 1, 0):
                G[c] = h[c].T @ d + l2 * W[c]
                G[3 + c] = d.sum(0)
                d = (d @ W[c].T) * m[c - 1] if c else d  # retour
            k += 1
            for j, g in enumerate(G):
                if optim == "sgd":
                    W[j] -= pas * g
                elif optim == "inertie":
                    M[j] = 0.9 * M[j] + g
                    W[j] -= pas * M[j]
                else:
                    M[j] = 0.9 * M[j] + 0.1 * g
                    V[j] = 0.999 * V[j] + 0.001 * g * g
                    W[j] -= (
                        pas * (M[j] / (1 - 0.9**k)) / (np.sqrt(V[j] / (1 - 0.999**k)) + 1e-8)
                    )
        f = lambda Q: (lambda h: (h @ W[2] + W[5]).argmax(1))(
            np.maximum(0, np.maximum(0, Q @ W[0] + W[3]) @ W[1] + W[4])
        )
        H.append((100 * (f(A[:n]) == a[:n]).mean(), 100 * (f(T) == t).mean()))
    return H


if __name__ == "__main__":
    print(
        "64 entrées, deux couches de 64, 10 sorties. Exactitude d'examen après :      1 tour   3 tours   10 tours   30 tours"
    )
    for n, o, p in (
        ("descente simple, pas 0,002", "sgd", 0.002),
        ("descente simple, pas 0,1", "sgd", 0.1),
        ("avec inertie, pas 0,02", "inertie", 0.02),
        ("Adam, pas 0,002", "adam", 0.002),
        ("Adam, pas 0,2 : trop grand", "adam", 0.2),
    ):
        H = reseau(optim=o, pas=p)
        print(f"  {n:64s} " + "  ".join(f"{H[k-1][1]:6.1f} %" for k in (1, 3, 10, 30)))
    print("\nPeu de données (150 images). Moyenne de 5 essais       apprentissage   examen")
    for n, k in (
        ("sans précaution", {}),
        ("pénalité L2", dict(l2=0.02)),
        ("abandon de 40 % des neurones", dict(abandon=0.4)),
        ("les deux", dict(l2=0.02, abandon=0.4)),
    ):
        Q = np.mean([reseau(128, n=150, tours=150, graine=g, **k)[-1] for g in range(5)], 0)
        print(f"  {n:44s} {Q[0]:16.1f} % {Q[1]:8.1f} %")
