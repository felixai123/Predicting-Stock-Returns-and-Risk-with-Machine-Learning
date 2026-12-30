# Stap 5: kloppen de voorspellingen, en leveren ze geld op?
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGUREN, KOSTEN_BPS, MODELLEN, TOP
from hulp import ic_per_maand, lees_sql, print_verschil, t_waarde


def laad_voorspellingen():
    # De laatste maand heeft nog geen rendement en valt weg
    return lees_sql("SELECT * FROM predictions WHERE fwd_ret IS NOT NULL",
                    datums=["date"])


# ---------- Voorspelkracht ----------

def ic_alle_modellen(voorspellingen):
    ic = {}
    for model in MODELLEN:
        ic[model] = ic_per_maand(voorspellingen, model)
    return pd.DataFrame(ic)


def ic_tabel(ic):
    return pd.DataFrame({
        "gem_IC": ic.mean(),
        "std_IC": ic.std(),
        "IC_IR_jaar": ic.mean() / ic.std() * np.sqrt(12),
        "t": ic.apply(t_waarde),
        "maanden_positief": (ic > 0).mean(),
    })


# ---------- Portefeuille ----------

def kies_gewichten(maand, model, top):
    # Zonder model kopen we alles, anders alleen de beste aandelen
    if model is None:
        gekozen = maand.index
    else:
        aantal = max(1, round(len(maand) * top))
        gekozen = maand[model].nlargest(aantal).index
    return pd.Series(1 / len(gekozen), index=gekozen)


def backtest(voorspellingen, model, top=TOP, kosten_bps=KOSTEN_BPS,
             gewichten=kies_gewichten):
    oud = pd.Series(dtype=float)
    resultaten = []

    for datum, maand in voorspellingen.groupby("date"):
        maand = maand.set_index("ticker")
        nieuw = gewichten(maand, model, top)
        rendement = maand.loc[nieuw.index, "fwd_ret"]

        # Alles wat je koopt en verkoopt kost geld
        verhandeld = nieuw.sub(oud, fill_value=0).abs().sum()
        kosten = verhandeld * kosten_bps / 10_000

        # Rendement van de hele portefeuille
        bruto = (nieuw * rendement).sum()
        netto = (1 - kosten) * (1 + bruto) - 1
        resultaten.append({"date": datum, "netto": netto, "verhandeld": verhandeld})

        # Stijgers wegen aan het eind van de maand zwaarder
        oud = nieuw * (1 + rendement) / (1 + bruto)

    return pd.DataFrame(resultaten).set_index("date")


# ---------- Kengetallen ----------

def grootste_daling(vermogen):
    # Hoe ver zakte je maximaal vanaf een top?
    top = vermogen.cummax().clip(lower=1)
    return (vermogen / top - 1).min()


def information_ratio(rendement, benchmark):
    # Extra rendement per eenheid extra risico
    extra = rendement - benchmark
    risico = extra.std() * np.sqrt(12)
    if risico == 0:
        return np.nan
    return extra.mean() * 12 / risico


def kengetallen(rendement, benchmark):
    vermogen = (1 + rendement).cumprod()
    jaren = len(rendement) / 12
    return {
        "rendement_jaar": vermogen.iloc[-1] ** (1 / jaren) - 1,
        "volatiliteit": rendement.std() * np.sqrt(12),
        "sharpe_rf0": rendement.mean() / rendement.std() * np.sqrt(12),
        "max_drawdown": grootste_daling(vermogen),
        "info_ratio": information_ratio(rendement, benchmark),
    }


def resultaten_tabel(tests, benchmark):
    # Een rij met kengetallen per portefeuille
    rijen = {}
    for naam, test in tests.items():
        rijen[naam] = kengetallen(test["netto"], benchmark)
        # Delen door 2, want kopen en verkopen tellen allebei mee
        rijen[naam]["omzet_per_maand"] = test["verhandeld"].iloc[1:].mean() / 2
    return pd.DataFrame(rijen).T


# ---------- Grafieken ----------

def teken_vermogen(tests):
    fig, ax = plt.subplots(figsize=(9, 5))
    for naam, test in tests.items():
        ax.plot((1 + test["netto"]).cumprod(), label=naam)
    ax.set(yscale="log", title="Groei van 1 dollar, na kosten", ylabel="Waarde (log)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGUREN / "vermogen.png", dpi=150)


def teken_ic(ic):
    fig, ax = plt.subplots(figsize=(9, 5))
    ic.cumsum().plot(ax=ax, title="Cumulatieve IC", xlabel="")
    fig.tight_layout()
    fig.savefig(FIGUREN / "cumulatieve_ic.png", dpi=150)


def main():
    voorspellingen = laad_voorspellingen()

    # Vraag 1: kloppen de voorspellingen?
    ic = ic_alle_modellen(voorspellingen)
    print("Information coefficient")
    print(ic_tabel(ic).round(3).to_string())
    print()
    print_verschil("ridge min score", ic["ridge"] - ic["score"])
    print_verschil("lgbm min score", ic["lgbm"] - ic["score"])

    # Vraag 2: leveren ze geld op?
    tests = {"universum": backtest(voorspellingen, None)}
    for model in MODELLEN:
        tests[model] = backtest(voorspellingen, model)
    tabel = resultaten_tabel(tests, tests["universum"]["netto"])
    print("\nResultaten na kosten")
    print(tabel.round(3).to_string())
    tabel.round(4).to_csv(FIGUREN / "resultaten.csv")

    teken_vermogen(tests)
    teken_ic(ic)
    plt.show()


if __name__ == "__main__":
    main()
