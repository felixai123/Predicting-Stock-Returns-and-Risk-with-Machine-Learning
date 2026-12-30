# Stap 7: vergelijk elk aandeel alleen met zijn eigen sector
import matplotlib.pyplot as plt
import pandas as pd

from config import FACTOREN, FIGUREN, MODELLEN, TOP
from hulp import lees_sql, print_verschil
from stap4_modellen import laad_panel, walk_forward
from stap5_backtest import (backtest, ic_alle_modellen, ic_tabel, kengetallen,
                            kies_gewichten, laad_voorspellingen)


def laad_sectoren():
    tabel = lees_sql("SELECT ticker, sector FROM stocks")
    return tabel.set_index("ticker")["sector"]


def maak_sectorneutraal(panel, sectoren):
    # Trek van elke rang het gemiddelde van de sector af
    panel = panel.copy()
    panel["sector"] = panel["ticker"].map(sectoren)
    gemiddelde = panel.groupby(["date", "sector"])[FACTOREN].transform("mean")
    panel[FACTOREN] = panel[FACTOREN] - gemiddelde
    return panel


def sectorgok(voorspellingen, model, sectoren):
    # Hoeveel wijkt de portefeuille af van de normale verdeling? 0 = niet
    afwijkingen = []
    for datum, maand in voorspellingen.groupby("date"):
        maand = maand.set_index("ticker")
        gekozen = kies_gewichten(maand, model, TOP).index
        gekocht = sectoren.loc[gekozen].value_counts(normalize=True)
        normaal = sectoren.loc[maand.index].value_counts(normalize=True)
        verschil = gekocht.sub(normaal, fill_value=0).abs().sum() / 2
        afwijkingen.append(verschil)
    return sum(afwijkingen) / len(afwijkingen)


def vergelijk_ic(gewoon, neutraal):
    ic_gewoon = ic_alle_modellen(gewoon)
    ic_neutraal = ic_alle_modellen(neutraal)
    print("\nIC gewoon")
    print(ic_tabel(ic_gewoon).round(3).to_string())
    print("\nIC sectorneutraal")
    print(ic_tabel(ic_neutraal).round(3).to_string())

    print("\nVerschil: sectorneutraal min gewoon")
    for model in MODELLEN:
        print_verschil(model, ic_neutraal[model] - ic_gewoon[model])


def vergelijk_portefeuilles(versies, sectoren, alles):
    rijen = {"universum": kengetallen(alles, alles)}
    rendementen = {}
    for model in MODELLEN:
        for versie, voorspellingen in versies.items():
            naam = f"{model} {versie}"
            netto = backtest(voorspellingen, model)["netto"]
            rendementen[naam] = netto
            rijen[naam] = kengetallen(netto, alles)
            rijen[naam]["sectorgok"] = sectorgok(voorspellingen, model, sectoren)

    tabel = pd.DataFrame(rijen).T
    print("\nResultaten na kosten")
    print(tabel.round(3).to_string())
    tabel.round(4).to_csv(FIGUREN / "sectorneutraal.csv")
    return rendementen


def teken_grafiek(rendementen, alles):
    fig, assen = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, model in zip(assen, MODELLEN):
        ax.plot((1 + alles).cumprod(), color="grey", label="universum")
        for versie in ["gewoon", "neutraal"]:
            ax.plot((1 + rendementen[f"{model} {versie}"]).cumprod(), label=versie)
        ax.set(title=model, yscale="log")
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
    fig.suptitle("Groei van 1 dollar, na kosten")
    fig.tight_layout()
    fig.savefig(FIGUREN / "sectorneutraal.png", dpi=150)
    plt.show()


def main():
    sectoren = laad_sectoren()
    gewoon = laad_voorspellingen()

    # Train de modellen opnieuw met sectorneutrale factoren
    panel = maak_sectorneutraal(laad_panel(), sectoren)
    neutraal, belang = walk_forward(panel)
    neutraal = neutraal.dropna(subset=["fwd_ret"])

    vergelijk_ic(gewoon, neutraal)
    alles = backtest(gewoon, None)["netto"]
    versies = {"gewoon": gewoon, "neutraal": neutraal}
    rendementen = vergelijk_portefeuilles(versies, sectoren, alles)
    teken_grafiek(rendementen, alles)


if __name__ == "__main__":
    main()
