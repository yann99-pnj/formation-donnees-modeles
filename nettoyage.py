"""Tout le nettoyage, en fonctions courtes. Chacune se lit, se teste et s'explique."""

import re
import unicodedata
import numpy as np
import pandas as pd


def lit_prix(x):
    """« 85 000 DH », « 85.000 dhs », « 8,50 M », « 85000 » -> 85000. Rien de lisible -> manquant."""
    s = str(x).lower().replace("\u202f", " ").strip()
    if s.endswith("m"):
        return float(s[:-1].strip().replace(",", ".")) * 10000  # millions de centimes
    s = re.sub(r"(dhs?|mad)\b|\s", "", s).replace(".", "")
    return float(s) if s.isdigit() else np.nan


def lit_km(x):
    s = str(x).lower()
    n = re.match(r"\s*([\d ]+)", s)
    if not n:
        return np.nan
    v = float(n[1].replace(" ", ""))
    return v * 1.609344 if "miles" in s else v * 1000 if "mille" in s else v


def lit_date(x):
    for f in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%y"):
        d = pd.to_datetime(x, format=f, errors="coerce")
        if not pd.isna(d):
            return d
    return pd.NaT


def simple(x):
    return (
        "".join(c for c in unicodedata.normalize("NFD", str(x)) if not unicodedata.combining(c))
        .strip()
        .lower()
    )


VILLES = {
    "fes": "Fès",
    "fez": "Fès",
    "casa": "Casablanca",
    "casablanca": "Casablanca",
    "cassablanca": "Casablanca",
    "rabat": "Rabat",
    "tanger": "Tanger",
    "tangier": "Tanger",
    "agadir": "Agadir",
    "marrakech": "Marrakech",
    "marrakesh": "Marrakech",
    "kech": "Marrakech",
}


def types(D):
    D = D.copy()
    D["prix"] = D.prix.map(lit_prix)
    D["km"] = D.km.map(lit_km).round(-2)
    D["date"] = D.date.map(lit_date)
    D["ville"] = D.ville.map(lambda v: VILLES.get(simple(v), "inconnue"))
    D["marque"] = D.marque.str.strip().str.capitalize()
    D["carburant"] = D.carburant.map(
        lambda c: {"gasoil": "diesel", "?": np.nan}.get(simple(c), simple(c))
    )
    D["boite"] = D.boite.replace("", np.nan)
    return D


def doublons(D):
    D = D.drop_duplicates()
    return D.drop_duplicates(
        ["date", "marque", "ville", "annee", "km", "puissance", "prix"]
    )  # même voiture, autre identifiant


def impossibles(D):
    """Une valeur impossible devient manquante. On n'efface la ligne que si c'est la cible."""
    D = D.copy()
    D.loc[~D.annee.between(1990, 2026), "annee"] = np.nan
    D.loc[D.km >= 900000, "km"] = np.nan
    D.loc[D.puissance < 3, "puissance"] = np.nan
    D.loc[D.prix < 5000, "prix"] = np.nan
    return D.dropna(subset=["prix"])


def nettoie(D):
    return impossibles(doublons(types(D))).reset_index(drop=True)
