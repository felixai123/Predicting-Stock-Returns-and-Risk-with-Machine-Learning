# Stap 2: de data controleren met SQL
from hulp import lees_sql

# Hoeveel data hebben we?
OMVANG = """
SELECT COUNT(*) AS rijen,
       COUNT(DISTINCT ticker) AS tickers,
       MIN(date) AS van,
       MAX(date) AS tot
FROM prices
"""

# Welke aandelen kwamen later naar de beurs?
KORTE_HISTORIE = """
SELECT ticker, MIN(date) AS van, MAX(date) AS tot, COUNT(*) AS dagen
FROM prices
GROUP BY ticker
ORDER BY dagen
LIMIT 10
"""

# Een koers kan nooit nul of negatief zijn
ONMOGELIJK = """
SELECT *
FROM prices
WHERE close <= 0 OR adj_close <= 0 OR volume < 0
"""

# LAG pakt de koers van de vorige dag
GROTE_SPRONGEN = """
WITH rendementen AS (
    SELECT date, ticker,
           adj_close / LAG(adj_close) OVER (
               PARTITION BY ticker ORDER BY date) - 1 AS rendement
    FROM prices
)
SELECT date, ticker, ROUND(rendement, 3) AS rendement
FROM rendementen
WHERE ABS(rendement) > 0.25
ORDER BY ABS(rendement) DESC
"""

# Missen er dagen tussen twee koersen?
GATEN = """
WITH stappen AS (
    SELECT ticker, date,
           LAG(date) OVER (PARTITION BY ticker ORDER BY date) AS vorige
    FROM prices
)
SELECT ticker, vorige, date
FROM stappen
WHERE julianday(date) - julianday(vorige) > 7
"""

PER_SECTOR = """
SELECT sector, COUNT(*) AS aantal
FROM stocks
GROUP BY sector
ORDER BY aantal DESC
"""


def controleer(titel, query):
    print(f"\n--- {titel} ---")
    print(lees_sql(query).to_string(index=False))


def main():
    controleer("Omvang", OMVANG)
    controleer("Kortste historie", KORTE_HISTORIE)
    controleer("Onmogelijke waarden (hoort leeg te zijn)", ONMOGELIJK)
    controleer("Dagrendementen groter dan 25%", GROTE_SPRONGEN)
    controleer("Gaten van meer dan 7 dagen (hoort leeg te zijn)", GATEN)
    controleer("Aandelen per sector", PER_SECTOR)


if __name__ == "__main__":
    main()
