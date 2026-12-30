# Kleine functies die meerdere scripts gebruiken
import sqlite3

import numpy as np
import pandas as pd

from config import DB, SEED


def lees_sql(query, datums=None):
    # Haal een tabel uit de database
    con = sqlite3.connect(DB)
    tabel = pd.read_sql(query, con, parse_dates=datums)
    con.close()
    return tabel


def schrijf_tabel(tabel, naam):
    # Zet een tabel in de database en vervang de oude versie
    tabel = tabel.copy()
    for kolom in ["date", "target_end"]:
        if kolom in tabel:
            tabel[kolom] = tabel[kolom].dt.strftime("%Y-%m-%d")
    con = sqlite3.connect(DB)
    tabel.to_sql(naam, con, if_exists="replace", index=False)
    con.close()


def bekend_op(tabel, datum):
    # Houd alleen rijen over waarvan de uitkomst toen al bekend was
    return tabel[tabel["target_end"] <= datum]


def ic_per_maand(tabel, voorspelling, echt="fwd_ret"):
    # Lijkt de voorspelde volgorde op de echte? 1 = perfect, 0 = gokken
    ic = {}
    for datum, maand in tabel.groupby("date"):
        ic[datum] = maand[voorspelling].corr(maand[echt], method="spearman")
    return pd.Series(ic)


def t_waarde(x):
    # Voorbij 2 of -2 is toeval onwaarschijnlijk
    return x.mean() / x.std() * np.sqrt(len(x))


def bootstrap(verschil, blok=6, herhalingen=5000):
    # Maak 5000 nieuwe geschiedenissen uit blokken van 6 maanden
    rng = np.random.default_rng(SEED)
    x = verschil.to_numpy()
    aantal_blokken = int(np.ceil(len(x) / blok))

    # Kies willekeurige beginpunten en maak de blokken af
    begin = rng.integers(0, len(x) - blok + 1, size=(herhalingen, aantal_blokken))
    plekken = begin[:, :, None] + np.arange(blok)
    plekken = plekken.reshape(herhalingen, -1)[:, :len(x)]

    # Het 95%-interval van het gemiddelde
    gemiddelden = x[plekken].mean(axis=1)
    return np.percentile(gemiddelden, [2.5, 97.5])


def print_verschil(naam, verschil):
    laag, hoog = bootstrap(verschil)
    print(f"{naam}: {verschil.mean():.4f} (t = {t_waarde(verschil):.2f}, "
          f"95%-interval [{laag:.4f}, {hoog:.4f}])")
