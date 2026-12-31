"""Dix minutes à regarder avant de toucher à quoi que ce soit."""

import pandas as pd

D = pd.read_csv("annonces_sales.csv")
print(D.shape, "\n")
print(
    pd.DataFrame(
        {
            "type": D.dtypes.astype(str),
            "manquants %": (100 * D.isna().mean()).round(1),
            "valeurs différentes": D.nunique(),
            "exemple": D.iloc[3].astype(str),
        }
    ).to_string()
)
print(
    "\nVilles :",
    D.ville.nunique(),
    "écritures pour 6 villes\n",
    D.ville.value_counts().head(9).to_dict(),
)
print(
    "\nPrix, quatre façons de l'écrire :",
    D.prix[D.prix.str.contains("DH", na=False)].iloc[0],
    "|",
    D.prix[D.prix.str.contains("dhs", na=False)].iloc[0],
    "|",
    D.prix[D.prix.str.contains("M", na=False)].iloc[0],
    "|",
    D.prix[D.prix.str.fullmatch(r"\d{4,}", na=False)].iloc[0],
)
print(
    "Années : de",
    D.annee.min(),
    "à",
    D.annee.max(),
    "   Puissance minimale :",
    D.puissance.min(),
)
print(
    "Lignes identiques :",
    D.duplicated().sum(),
    "  Identifiants répétés :",
    D.id.duplicated().sum(),
)
