"""Chaque colonne dans sa vraie nature : nombre, date, catégorie. Et la preuve que ça marche."""

import pandas as pd
from nettoyage import *
from fabrique import verite

for t in ("85 000 DH", "85.000 dhs", "8,50 M", "85000", "à débattre"):
    print(f"  {t:12s} -> {lit_prix(t)}")
for t in ("120000", "120 mille", "74565 miles"):
    print(f"  {t:12s} -> {lit_km(t):.0f} km")
D = types(pd.read_csv("annonces_sales.csv"))
V = verite().set_index("id")
U = D[D.id <= 6000].drop_duplicates("id").set_index("id")
print("\nVérifié contre la vérité, sur les lignes lisibles :")
ok = (U.date == V.date.reindex(U.index)).mean()
print(f"  dates exactes          {100*ok:.1f} %")
print(f"  villes exactes         {100*(U.ville == V.ville.reindex(U.index)).mean():.1f} %")
p = U.prix[U.prix > 5000]
print(f"  prix à 100 DH près     {100*((p-V.prix.reindex(p.index)).abs() <= 100).mean():.1f} %")
naif = pd.to_datetime("03/04/2026")
print(
    f"\nPiège : « 03/04/2026 » lu sans préciser le format devient le {naif:%d/%m/%Y}. Le 3 avril est devenu le 4 mars."
)
