# Stap 1: koersen downloaden en in een SQL-database zetten
import sqlite3
import time

import pandas as pd
import yfinance as yf

from config import BENCHMARK, DB, START, UNIVERSUM

TABELLEN = """
CREATE TABLE IF NOT EXISTS stocks (
    ticker TEXT PRIMARY KEY,
    sector TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prices (
    date      TEXT NOT NULL,
    ticker    TEXT NOT NULL,
    close     REAL NOT NULL,
    adj_close REAL NOT NULL,
    volume    REAL,
    PRIMARY KEY (ticker, date)
);
CREATE INDEX IF NOT EXISTS idx_prices_date ON prices(date);
"""


def maak_aandelenlijst():
    # Maak een lijst met (ticker, sector)
    lijst = []
    for sector, tickers in UNIVERSUM.items():
        for ticker in tickers.split():
            lijst.append((ticker, sector))
    return lijst


def haal_koersen_op(tickers):
    # auto_adjust=False geeft de gewone en de gecorrigeerde koers
    ruw = yf.download(tickers, start=START, auto_adjust=False, progress=False)
    if ruw.empty:
        return None

    # Van een brede tabel naar een rij per aandeel per dag
    koersen = ruw.stack(level="Ticker", future_stack=True).reset_index()
    koersen = koersen.rename(columns={
        "Date": "date", "Ticker": "ticker", "Close": "close",
        "Adj Close": "adj_close", "Volume": "volume"})
    koersen["date"] = pd.to_datetime(koersen["date"]).dt.strftime("%Y-%m-%d")
    koersen = koersen[["date", "ticker", "close", "adj_close", "volume"]]

    # Dagen zonder koers weglaten
    return koersen.dropna(subset=["close", "adj_close"])


def sla_koersen_op(con, koersen):
    # Eerst oude rijen weg, want adj_close verandert achteraf door dividend
    for ticker in koersen["ticker"].unique():
        con.execute("DELETE FROM prices WHERE ticker = ?", (ticker,))
    koersen.to_sql("prices", con, if_exists="append", index=False)
    con.commit()


def print_ontbrekend(con, tickers):
    rijen = con.execute("SELECT DISTINCT ticker FROM prices").fetchall()
    aanwezig = {rij[0] for rij in rijen}
    ontbreekt = sorted(set(tickers) - aanwezig)
    print("Ontbreekt:", ontbreekt or "niets")


def main():
    aandelen = maak_aandelenlijst()
    tickers = [ticker for ticker, sector in aandelen] + [BENCHMARK]

    con = sqlite3.connect(DB)
    con.executescript(TABELLEN)
    con.executemany("INSERT OR REPLACE INTO stocks VALUES (?, ?)", aandelen)

    # Download in groepjes van 20
    for begin in range(0, len(tickers), 20):
        groep = tickers[begin:begin + 20]
        koersen = haal_koersen_op(groep)
        if koersen is None:
            print("Geen data voor:", groep)
            continue
        sla_koersen_op(con, koersen)
        print(f"{begin + len(groep)}/{len(tickers)} tickers verwerkt")
        time.sleep(2)      # even wachten, anders blokkeert Yahoo

    print_ontbrekend(con, tickers)
    con.close()


if __name__ == "__main__":
    main()
