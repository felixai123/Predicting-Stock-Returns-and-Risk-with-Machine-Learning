# Stap 6: blijft de conclusie staan als we iets veranderen?
import numpy as np
import pandas as pd

from config import KOSTEN_BPS, MODELLEN, SEED, TOP
from hulp import print_verschil
from stap4_modellen import laad_panel, walk_forward
from stap5_backtest import (backtest, ic_alle_modellen, information_ratio,
                            laad_voorspellingen)


def vergelijk_met_alles(voorspellingen, top, kosten):
    # Is een model beter dan alle aandelen kopen? Boven 0 is beter
    alles = backtest(voorspellingen, None, kosten_bps=kosten)["netto"]
    uitkomst = {}
    for model in MODELLEN:
        test = backtest(voorspellingen, model, top=top, kosten_bps=kosten)
        uitkomst[model] = information_ratio(test["netto"], alles)
    return uitkomst


def test_kosten(voorspellingen):
    print("Information ratio bij verschillende kosten (basispunten)")
    tabel = {}
    for kosten in [0, 5, 10, 25, 50]:
        tabel[kosten] = vergelijk_met_alles(voorspellingen, TOP, kosten)
    print(pd.DataFrame(tabel).round(2).to_string())


def test_aantal(voorspellingen):
    print("\nInformation ratio als je de beste 10%, 20% of 30% koopt")
    tabel = {}
    for top in [0.1, 0.2, 0.3]:
        tabel[top] = vergelijk_met_alles(voorspellingen, top, KOSTEN_BPS)
    print(pd.DataFrame(tabel).round(2).to_string())


def test_periodes(ic):
    print("\nGemiddelde IC per periode")
    midden = len(ic) // 2
    tabel = pd.DataFrame({
        "eerste helft": ic.iloc[:midden].mean(),
        "tweede helft": ic.iloc[midden:].mean(),
    })
    print(tabel.round(4).to_string())


def test_zekerheid(ic):
    print("\nVerschil met de simpele score")
    print_verschil("ridge", ic["ridge"] - ic["score"])
    print_verschil("lgbm", ic["lgbm"] - ic["score"])


def hussel_rendementen(panel):
    # Geef elk aandeel het rendement van een willekeurig ander aandeel
    rng = np.random.default_rng(SEED)
    panel = panel.copy()
    kolommen = ["fwd_ret", "target"]
    for rijen in panel.groupby("date").groups.values():
        volgorde = rng.permutation(len(rijen))
        gehusseld = panel.loc[rijen, kolommen].to_numpy()[volgorde]
        panel.loc[rijen, kolommen] = gehusseld
    return panel


def test_placebo():
    # Nu valt er niets te voorspellen, dus de IC hoort rond 0 te liggen
    print("\nPlacebotest")
    voorspellingen, belang = walk_forward(hussel_rendementen(laad_panel()))
    voorspellingen = voorspellingen.dropna(subset=["fwd_ret"])
    print(ic_alle_modellen(voorspellingen).mean().round(4).to_string())


def main():
    voorspellingen = laad_voorspellingen()
    ic = ic_alle_modellen(voorspellingen)
    test_kosten(voorspellingen)
    test_aantal(voorspellingen)
    test_periodes(ic)
    test_zekerheid(ic)
    test_placebo()


if __name__ == "__main__":
    main()
