"""Trois sortes de doublons, trois outils."""

import difflib
import pandas as pd
from nettoyage import *

B = pd.read_csv("annonces_sales.csv")
D = types(B)
print(f"Lignes au départ                          {len(B)}")
print(f"Copies exactes                            {B.duplicated().sum()}")
E1 = B.drop_duplicates()
print(
    f"Même voiture, autre identifiant, AVANT de normaliser   {E1.duplicated([c for c in B if c != 'id']).sum()}"
)
E2 = D.drop_duplicates()
print(
    f"La même recherche, APRÈS                               {E2.duplicated(['date', 'marque', 'ville', 'annee', 'km', 'puissance', 'prix']).sum()}"
)
print(f"Lignes restantes                          {len(doublons(D))}\n")
print("Presque pareil : ressemblance entre deux textes")
for a, b in (
    ("Cassablanca", "Casablanca"),
    ("Marrakesh", "Marrakech"),
    ("Kech", "Marrakech"),
    ("Rabat", "Agadir"),
):
    print(
        f"  {a:12s} {b:12s} {difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio():.2f}"
    )
