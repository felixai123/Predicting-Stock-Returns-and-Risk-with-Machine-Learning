# Stap 4: modellen trainen en rendement voorspellen
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

from config import EERSTE_TESTJAAR, FACTOREN, SEED, VALIDATIE_MAANDEN
from hulp import bekend_op, ic_per_maand, lees_sql, schrijf_tabel

# Instellingen die we uitproberen
RIDGE_OPTIES = [
    {"alpha": 1}, {"alpha": 10}, {"alpha": 100}, {"alpha": 1000}, {"alpha": 10000},
]
LGBM_OPTIES = [
    {"num_leaves": 4, "n_estimators": 50},
    {"num_leaves": 4, "n_estimators": 150},
    {"num_leaves": 4, "n_estimators": 300},
    {"num_leaves": 8, "n_estimators": 50},
    {"num_leaves": 8, "n_estimators": 150},
    {"num_leaves": 8, "n_estimators": 300},
]


def maak_ridge(optie):
    # Regressie met een straf (alpha) op grote gewichten
    return Ridge(**optie)


def maak_lgbm(optie):
    # Kleine bomen die langzaam leren, tegen overfitting
    return LGBMRegressor(
        **optie,
        learning_rate=0.03,
        min_child_samples=200,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=10,
        random_state=SEED,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )


def kies_optie(maak_model, opties, train):
    # Gebruik de laatste 24 maanden om de beste optie te kiezen
    maanden = sorted(train["date"].unique())
    start_validatie = maanden[-VALIDATIE_MAANDEN]
    validatie = train[train["date"] >= start_validatie].copy()
    leerdata = bekend_op(train, start_validatie)

    beste_optie, beste_ic = None, None
    for optie in opties:
        model = maak_model(optie)
        model.fit(leerdata[FACTOREN], leerdata["target"])
        validatie["voorspelling"] = model.predict(validatie[FACTOREN])
        ic = ic_per_maand(validatie, "voorspelling").fillna(0).mean()
        if beste_ic is None or ic > beste_ic:
            beste_optie, beste_ic = optie, ic
    return beste_optie


def train_model(maak_model, opties, train):
    # Kies de optie en train daarna op alle trainingsdata
    optie = kies_optie(maak_model, opties, train)
    model = maak_model(optie)
    model.fit(train[FACTOREN], train["target"])
    return model, optie


def bereken_belang(jaar, ridge, lgbm):
    # Hoe zwaar telt elke factor mee?
    winst = lgbm.booster_.feature_importance("gain")
    totaal = max(winst.sum(), 1e-12)
    return pd.DataFrame({
        "jaar": jaar,
        "factor": FACTOREN,
        "ridge_coef": ridge.coef_,
        "lgbm_belang": winst / totaal,
    })


def walk_forward(panel):
    # Train op het verleden, voorspel het jaar erna, schuif een jaar op
    met_uitkomst = panel.dropna(subset=["target"])
    laatste_jaar = panel["date"].dt.year.max()
    voorspellingen, belang = [], []

    for jaar in range(EERSTE_TESTJAAR, laatste_jaar + 1):
        test = panel[panel["date"].dt.year == jaar].copy()
        if test.empty:
            continue
        train = bekend_op(met_uitkomst, test["date"].min())

        ridge, optie_ridge = train_model(maak_ridge, RIDGE_OPTIES, train)
        lgbm, optie_lgbm = train_model(maak_lgbm, LGBM_OPTIES, train)

        # De simpele score is het gemiddelde van de zes rangen
        test["score"] = test[FACTOREN].mean(axis=1)
        test["ridge"] = ridge.predict(test[FACTOREN])
        test["lgbm"] = lgbm.predict(test[FACTOREN])

        voorspellingen.append(test)
        belang.append(bereken_belang(jaar, ridge, lgbm))
        print(jaar, "| train t/m", train["date"].max().date(),
              "| rijen", len(train), "|", optie_ridge, optie_lgbm)

    return pd.concat(voorspellingen), pd.concat(belang)


def laad_panel():
    return lees_sql("SELECT * FROM panel", datums=["date", "target_end"])


def main():
    voorspellingen, belang = walk_forward(laad_panel())

    kolommen = ["date", "ticker", "fwd_ret", "score", "ridge", "lgbm"]
    schrijf_tabel(voorspellingen[kolommen], "predictions")
    schrijf_tabel(belang, "importance")

    print("\nGemiddeld belang per factor")
    gemiddeld = belang.groupby("factor")[["ridge_coef", "lgbm_belang"]].mean()
    print(gemiddeld.round(4).to_string())


if __name__ == "__main__":
    main()
