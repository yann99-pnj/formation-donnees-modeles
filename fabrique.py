"""Fabrique le fichier sale de la formation : 6 000 annonces de voitures, INVENTÉES. Marques, prix et villes ne servent qu'à apprendre.
Comme on connaît la vérité, on pourra mesurer ce que chaque nettoyage rapporte."""

import numpy as np
import pandas as pd

MARQUES = {"Atlas": 1.0, "Nomad": 1.25, "Sirocco": 0.85, "Zellij": 1.6, "Rif": 0.75}
VILLES = {
    "Fès": 0,
    "Casablanca": 6000,
    "Rabat": 5000,
    "Tanger": 2000,
    "Agadir": 1000,
    "Marrakech": 3000,
}


def verite(n=6000, graine=7):
    r = np.random.default_rng(graine)
    m = r.choice(list(MARQUES), n, p=[0.3, 0.2, 0.25, 0.08, 0.17])
    an = 2026 - np.minimum(20, r.gamma(3, 2.4, n)).astype(int)
    age = 2026 - an
    km = np.maximum(500, age * r.normal(15500, 4200, n) + r.normal(4000, 3000, n)).round(-2)
    cv = r.choice([5, 6, 7, 8, 10, 12], n, p=[0.12, 0.35, 0.25, 0.15, 0.09, 0.04])
    carb = np.where(
        r.random(n) < 0.62, "diesel", np.where(r.random(n) < 0.85, "essence", "hybride")
    )
    boite = np.where(r.random(n) < 0.28 + 0.04 * (cv > 8), "auto", "manuelle")
    v = r.choice(list(VILLES), n, p=[0.2, 0.3, 0.17, 0.12, 0.09, 0.12])
    p = (
        210000
        * np.array([MARQUES[x] for x in m])
        * (cv / 7) ** 0.55
        * np.exp(-0.105 * age)
        * np.exp(-km / 520000)
        * np.where(boite == "auto", 1.09, 1)
        * np.where(carb == "hybride", 1.15, np.where(carb == "diesel", 1.04, 1))
    )
    p = (p + np.array([VILLES[x] for x in v])) * np.exp(r.normal(0, 0.09, n))
    d = pd.Timestamp("2026-01-01") + pd.to_timedelta(r.integers(0, 330, n), "D")
    return pd.DataFrame(
        dict(
            id=np.arange(1, n + 1),
            date=d,
            marque=m,
            ville=v,
            annee=an,
            km=km,
            puissance=cv,
            carburant=carb,
            boite=boite,
            prix=p.round(-2),
        )
    )


def salit(V, graine=11):
    r = np.random.default_rng(graine)
    S = V.astype(object).copy()
    n = len(V)
    alea = lambda p: r.random(n) < p
    f = r.choice(4, n, p=[0.6, 0.2, 0.12, 0.08])
    S["prix"] = [
        (
            f"{int(p)}"
            if k == 0
            else (
                f"{int(p):,}".replace(",", " ") + " DH"
                if k == 1
                else (
                    f"{int(p):,}".replace(",", ".") + " dhs"
                    if k == 2
                    else f"{p/10000:.2f}".replace(".", ",") + " M"
                )
            )
        )
        for p, k in zip(V.prix, f)
    ]  # M : millions de centimes
    q = r.choice(3, n, p=[0.7, 0.22, 0.08])
    S["km"] = [
        (
            f"{int(k)}"
            if j == 0
            else f"{int(k/1000)} mille" if j == 1 else f"{int(k*.621371)} miles"
        )
        for k, j in zip(V.km, q)
    ]
    g = r.choice(3, n, p=[0.6, 0.3, 0.1])
    S["date"] = [d.strftime(("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%y")[j]) for d, j in zip(V.date, g)]
    fautes = {
        "Fès": ["fes", "FES", "Fez", " Fès"],
        "Casablanca": ["casa", "CASABLANCA", "Casablanca ", "Cassablanca"],
        "Rabat": ["rabat", "RABAT"],
        "Tanger": ["tanger", "Tangier"],
        "Agadir": ["agadir"],
        "Marrakech": ["Marrakesh", "marrakech", "Kech"],
    }
    c = alea(0.35)
    S["ville"] = [r.choice(fautes[x]) if b else x for x, b in zip(V.ville, c)]
    S["marque"] = [x.upper() if b else x for x, b in zip(V.marque, alea(0.2))]
    S["carburant"] = [
        {"diesel": "gasoil"}.get(x, x.capitalize()) if b else x
        for x, b in zip(V.carburant, alea(0.25))
    ]
    S.loc[alea(0.012), "prix"] = "1"
    S.loc[alea(0.006), "prix"] = "à débattre"
    S.loc[alea(0.008), "annee"] = 2091
    S.loc[alea(0.01), "km"] = "999999"
    S.loc[alea(0.004), "puissance"] = 0
    age = 2026 - V.annee.to_numpy()
    S.loc[r.random(n) < np.clip(0.02 + 0.028 * age, 0, 0.5), "km"] = (
        np.nan
    )  # les vieilles voitures cachent leur kilométrage
    S.loc[alea(0.09), "puissance"] = np.nan
    S.loc[alea(0.06), "boite"] = ""
    S.loc[alea(0.03), "carburant"] = "?"
    a = S.sample(260, random_state=1)
    b = S.sample(180, random_state=2).copy()
    b["id"] = np.arange(n + 1, n + 181)
    b["ville"] = [str(x).upper() for x in b.ville]
    return pd.concat([S, a, b]).sample(frac=1, random_state=3).reset_index(drop=True)


if __name__ == "__main__":
    V = verite()
    S = salit(V)
    S.to_csv("annonces_sales.csv", index=False)
    print(
        f"annonces_sales.csv : {len(S)} lignes, {len(S.columns)} colonnes, pour {len(V)} vraies voitures\n"
    )
    print(S.head(8).to_string(index=False))
