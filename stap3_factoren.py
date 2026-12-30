# Stap 3: zes kenmerken (factoren) per aandeel per maand berekenen
import numpy as np
import pandas as pd

from config import BENCHMARK, FACTOREN
from hulp import lees_sql, schrijf_tabel


# ---------- Data laden ----------

def laad_prijzen():
    df = lees_sql("SELECT * FROM prices", datums=["date"])
    df["omzet"] = df["close"] * df["volume"]

    # Tabellen met dagen als rijen en aandelen als kolommen
    koers = df.pivot(index="date", columns="ticker", values="adj_close")
    omzet = df.pivot(index="date", columns="ticker", values="omzet")

    # Gebruik alleen dagen waarop de beurs open was
    dagen = koers.index[koers[BENCHMARK].notna()]
    return koers.loc[dagen], omzet.loc[dagen]


# ---------- De zes factoren (hoger = verwacht beter) ----------

def momentum(koers):
    # Rendement van 12 maanden tot 1 maand geleden
    return koers.shift(21) / koers.shift(252) - 1


def afstand_tot_top(koers):
    # 1 betekent: op de hoogste koers van het jaar
    top = koers.rolling(252, min_periods=200).max()
    return koers / top


def omkering(koers):
    # Een daling in de laatste maand geeft een hoge waarde
    return -(koers / koers.shift(21) - 1)


def lage_volatiliteit(rendement):
    # Rustige aandelen krijgen een hoge waarde
    return -rendement.rolling(126, min_periods=100).std()


def lage_beta(rendement, markt):
    # Beta = hoe sterk een aandeel meebeweegt met de markt
    covariantie = rendement.rolling(252, min_periods=200).cov(markt)
    variantie = markt.rolling(252, min_periods=200).var()
    return -covariantie.div(variantie, axis=0)


def illiquiditeit(rendement, omzet):
    # Veel beweging bij weinig handel geeft een hoge waarde
    per_dollar = rendement.abs() / omzet.where(omzet > 0)
    return per_dollar.rolling(126, min_periods=100).mean()


def bereken_factoren(koers, omzet):
    markt = koers[BENCHMARK].pct_change(fill_method=None)
    koers = koers.drop(columns=BENCHMARK)
    omzet = omzet.drop(columns=BENCHMARK)
    rendement = koers.pct_change(fill_method=None)

    return {
        "mom_12_1": momentum(koers),
        "high_52w": afstand_tot_top(koers),
        "rev_1m": omkering(koers),
        "laag_vol": lage_volatiliteit(rendement),
        "laag_beta": lage_beta(rendement, markt),
        "illiq": illiquiditeit(rendement, omzet),
    }


# ---------- Van dagen naar maanden ----------

def maak_kalender(dagen):
    # Signaal op de laatste dag van de maand, kopen op de dag erna
    kalender = pd.DataFrame({"signaal": dagen})
    kalender["koopdag"] = kalender["signaal"].shift(-1)

    maand = kalender["signaal"].dt.to_period("M")
    kalender = kalender.groupby(maand).tail(1).dropna()

    # Verkopen op de koopdag van de volgende maand
    kalender["verkoopdag"] = kalender["koopdag"].shift(-1)
    return kalender.set_index("signaal")


def volgend_rendement(koers, kalender):
    # Wat verdien je van koopdag tot verkoopdag?
    prijs = koers.drop(columns=BENCHMARK).loc[kalender["koopdag"]]
    rendement = prijs.shift(-1) / prijs - 1
    rendement.index = kalender.index
    return rendement


def maak_lang(tabel, naam):
    # Van een brede tabel naar een rij per aandeel per maand
    return tabel.stack(future_stack=True).rename(naam)


def maak_rang(tabel, kolom):
    # Rang binnen de maand, van ongeveer -0,5 tot 0,5
    return tabel.groupby("date")[kolom].rank(pct=True) - 0.5


def maak_panel(koers, omzet):
    kalender = maak_kalender(koers.index)

    # Zet alle factoren en het rendement naast elkaar
    kolommen = []
    for naam, waarden in bereken_factoren(koers, omzet).items():
        kolommen.append(maak_lang(waarden.loc[kalender.index], naam))
    kolommen.append(maak_lang(volgend_rendement(koers, kalender), "fwd_ret"))
    panel = pd.concat(kolommen, axis=1)
    panel.index.names = ["date", "ticker"]
    panel = panel.reset_index()

    # Vanaf deze datum is het rendement bekend
    panel["target_end"] = panel["date"].map(kalender["verkoopdag"])

    # Rijen met ontbrekende factoren weglaten
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna(subset=FACTOREN)

    # Maak van alle waarden een rang
    for factor in FACTOREN:
        panel[factor] = maak_rang(panel, factor)
    panel["target"] = maak_rang(panel, "fwd_ret")
    return panel.reset_index(drop=True)


def main():
    koers, omzet = laad_prijzen()
    panel = maak_panel(koers, omzet)
    schrijf_tabel(panel, "panel")

    print(panel.tail().to_string())
    print("\nMaanden:", panel["date"].nunique(), "| rijen:", len(panel))
    print("\nCorrelatie tussen factoren")
    print(panel[FACTOREN].corr().round(2).to_string())


if __name__ == "__main__":
    main()
