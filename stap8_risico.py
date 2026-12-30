# Stap 8: voorspel het risico (volatiliteit) in plaats van het rendement
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression

from config import (BENCHMARK, EERSTE_TESTJAAR, FIGUREN, SEED,
                    VALIDATIE_MAANDEN)
from hulp import bekend_op, ic_per_maand, print_verschil
from stap3_factoren import (laad_prijzen, maak_kalender, maak_lang,
                            volgend_rendement)
from stap5_backtest import backtest, resultaten_tabel

KENMERKEN = ["vol_week", "vol_maand", "vol_halfjaar", "markt_week", "markt_maand"]
RISICOMODELLEN = ["laatste_maand", "lineair", "lgbm"]
OPTIES = [
    {"num_leaves": 4, "n_estimators": 100},
    {"num_leaves": 4, "n_estimators": 300},
    {"num_leaves": 8, "n_estimators": 100},
    {"num_leaves": 8, "n_estimators": 300},
    {"num_leaves": 16, "n_estimators": 100},
    {"num_leaves": 16, "n_estimators": 300},
]


# ---------- Kenmerken maken ----------

def naar_log_jaar(volatiliteit):
    # Omrekenen naar een jaar. Logs maken uitschieters minder groot
    per_jaar = volatiliteit * np.sqrt(252)
    return np.log(per_jaar.clip(lower=0.01))


def historische_vol(rendement, dagen):
    # Hoe hard bewoog het de afgelopen dagen?
    return naar_log_jaar(rendement.rolling(dagen).std())


def echte_vol(rendement, kalender):
    # Hoe hard bewoog het terwijl we het aandeel hadden?
    uitkomst = pd.DataFrame(np.nan, index=kalender.index, columns=rendement.columns)
    for signaal, rij in kalender.dropna().iterrows():
        na_koop = rendement.index > rij["koopdag"]
        tot_verkoop = rendement.index <= rij["verkoopdag"]
        periode = rendement[na_koop & tot_verkoop]

        # Minder dan 10 dagen is te weinig
        genoeg = periode.notna().sum() >= 10
        uitkomst.loc[signaal] = naar_log_jaar(periode.std().where(genoeg))
    return uitkomst


def maak_risicopanel(koers):
    kalender = maak_kalender(koers.index)
    rendement = koers.pct_change(fill_method=None)
    markt = rendement[BENCHMARK]
    rendement = rendement.drop(columns=BENCHMARK)

    # Kenmerken per aandeel
    signaal = kalender.index
    kolommen = [
        maak_lang(historische_vol(rendement, 5).loc[signaal], "vol_week"),
        maak_lang(historische_vol(rendement, 21).loc[signaal], "vol_maand"),
        maak_lang(historische_vol(rendement, 126).loc[signaal], "vol_halfjaar"),
        maak_lang(echte_vol(rendement, kalender), "echt"),
        maak_lang(volgend_rendement(koers, kalender), "fwd_ret"),
    ]
    panel = pd.concat(kolommen, axis=1)
    panel.index.names = ["date", "ticker"]
    panel = panel.reset_index()

    # Kenmerken van de hele markt
    panel["markt_week"] = panel["date"].map(historische_vol(markt, 5))
    panel["markt_maand"] = panel["date"].map(historische_vol(markt, 21))
    panel["target_end"] = panel["date"].map(kalender["verkoopdag"])
    return panel.dropna(subset=KENMERKEN).reset_index(drop=True)


def test_lookahead(koers, panel):
    # De kenmerken mogen niet veranderen als latere koersen ontbreken
    kort = maak_risicopanel(koers.iloc[:int(len(koers) * 0.6)])
    kort = kort.set_index(["date", "ticker"])
    zelfde_rijen = panel.set_index(["date", "ticker"]).loc[kort.index]
    assert np.allclose(kort[KENMERKEN], zelfde_rijen[KENMERKEN]), "Look-ahead bias!"
    print("Look-ahead-test: OK")


# ---------- Modellen ----------

def maak_lgbm(optie):
    return LGBMRegressor(
        **optie,
        learning_rate=0.03,
        min_child_samples=200,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=10,
        random_state=SEED,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )


def kies_optie(train):
    # Kies de optie met de kleinste fout in de laatste 24 maanden
    start_validatie = sorted(train["date"].unique())[-VALIDATIE_MAANDEN]
    validatie = train[train["date"] >= start_validatie]
    leerdata = bekend_op(train, start_validatie)

    beste_optie, kleinste_fout = None, None
    for optie in OPTIES:
        model = maak_lgbm(optie).fit(leerdata[KENMERKEN], leerdata["echt"])
        voorspelling = model.predict(validatie[KENMERKEN])
        fout = ((voorspelling - validatie["echt"]) ** 2).mean()
        if kleinste_fout is None or fout < kleinste_fout:
            beste_optie, kleinste_fout = optie, fout
    return beste_optie


def walk_forward_risico(panel):
    # Train op het verleden, voorspel het jaar erna, schuif een jaar op
    met_uitkomst = panel.dropna(subset=["echt"])
    laatste_jaar = panel["date"].dt.year.max()
    voorspellingen, belang = [], []

    for jaar in range(EERSTE_TESTJAAR, laatste_jaar + 1):
        test = panel[panel["date"].dt.year == jaar].copy()
        if test.empty:
            continue
        train = bekend_op(met_uitkomst, test["date"].min())

        optie = kies_optie(train)
        lineair = LinearRegression().fit(train[KENMERKEN], train["echt"])
        lgbm = maak_lgbm(optie).fit(train[KENMERKEN], train["echt"])

        # Simpele regel: volgende maand is net zo wild als deze maand
        test["laatste_maand"] = test["vol_maand"]
        test["lineair"] = lineair.predict(test[KENMERKEN])
        test["lgbm"] = lgbm.predict(test[KENMERKEN])
        voorspellingen.append(test)

        winst = lgbm.booster_.feature_importance("gain")
        belang.append(pd.DataFrame({
            "lineair_coef": lineair.coef_,
            "lgbm_belang": winst / winst.sum(),
        }, index=KENMERKEN))
        print(jaar, "| train t/m", train["date"].max().date(), "|", optie)

    gemiddeld_belang = sum(belang) / len(belang)
    return pd.concat(voorspellingen), gemiddeld_belang


# ---------- Beoordelen ----------

def fout_per_maand(voorspellingen, model):
    # Het verschil in het kwadraat, gemiddeld per maand
    fout = (voorspellingen[model] - voorspellingen["echt"]) ** 2
    return fout.groupby(voorspellingen["date"]).mean()


def beoordeel(voorspellingen):
    fout, ic = {}, {}
    for model in RISICOMODELLEN:
        fout[model] = fout_per_maand(voorspellingen, model)
        ic[model] = ic_per_maand(voorspellingen, model, echt="echt").mean()
    fout = pd.DataFrame(fout)

    gemiddeld = fout.mean()
    tabel = pd.DataFrame({
        "fout": gemiddeld,
        "beter_dan_laatste_maand": 1 - gemiddeld / gemiddeld["laatste_maand"],
        "gem_IC": pd.Series(ic),
    })
    print("\nHoe goed is de risicovoorspelling?")
    print(tabel.round(3).to_string())
    tabel.round(4).to_csv(FIGUREN / "risico_voorspelling.csv")

    print("\nVerschil in fout (negatief = eerste model is beter)")
    print_verschil("lineair min laatste_maand", fout["lineair"] - fout["laatste_maand"])
    print_verschil("lgbm min laatste_maand", fout["lgbm"] - fout["laatste_maand"])
    print_verschil("lgbm min lineair", fout["lgbm"] - fout["lineair"])


def gewicht_op_risico(maand, model, top):
    # Rustige aandelen krijgen meer gewicht, wilde minder
    gewicht = 1 / np.exp(maand[model])
    return gewicht / gewicht.sum()


def test_portefeuilles(voorspellingen):
    tests = {"gelijk gewicht": backtest(voorspellingen, None)}
    for model in RISICOMODELLEN:
        tests[f"risico: {model}"] = backtest(voorspellingen, model,
                                             gewichten=gewicht_op_risico)
    tabel = resultaten_tabel(tests, tests["gelijk gewicht"]["netto"])
    print("\nPortefeuille na kosten")
    print(tabel.round(3).to_string())
    tabel.round(4).to_csv(FIGUREN / "risico_portefeuille.csv")
    return tests


# ---------- Grafieken ----------

def teken_grafiek(voorspellingen, tests):
    fig, (links, rechts) = plt.subplots(1, 2, figsize=(13, 4.5))

    # Links: voorspeld en echt risico, terug van logs naar procenten
    kolommen = ["echt", "lineair", "lgbm"]
    risico = np.exp(voorspellingen.groupby("date")[kolommen].mean()) * 100
    for kolom in kolommen:
        links.plot(risico[kolom], label=kolom)
    links.set(title="Gemiddeld risico: voorspeld en echt",
              ylabel="Volatiliteit per jaar (%)")
    links.legend()

    # Rechts: hoe ver sta je onder de laatste top?
    for naam in ["gelijk gewicht", "risico: lgbm"]:
        vermogen = (1 + tests[naam]["netto"]).cumprod()
        top = vermogen.cummax().clip(lower=1)
        rechts.plot((vermogen / top - 1) * 100, label=naam)
    rechts.set(title="Daling vanaf de top", ylabel="%")
    rechts.legend()

    fig.tight_layout()
    fig.savefig(FIGUREN / "risico.png", dpi=150)
    plt.show()


def main():
    koers, omzet = laad_prijzen()
    panel = maak_risicopanel(koers)
    test_lookahead(koers, panel)

    voorspellingen, belang = walk_forward_risico(panel)
    voorspellingen = voorspellingen.dropna(subset=["echt", "fwd_ret"])

    beoordeel(voorspellingen)
    print("\nWat gebruiken de modellen?")
    print(belang.round(3).to_string())
    tests = test_portefeuilles(voorspellingen)
    teken_grafiek(voorspellingen, tests)


if __name__ == "__main__":
    main()
