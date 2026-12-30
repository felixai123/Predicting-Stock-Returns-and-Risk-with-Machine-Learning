# Alle instellingen van het project
from pathlib import Path

# Mappen en bestanden
MAP = Path(__file__).resolve().parent
DB = MAP / "data" / "factor.db"
FIGUREN = MAP / "figuren"
DB.parent.mkdir(exist_ok=True)
FIGUREN.mkdir(exist_ok=True)

# Data
START = "2010-01-01"
BENCHMARK = "SPY"          # volgt de Amerikaanse markt

# Modellen
EERSTE_TESTJAAR = 2016
VALIDATIE_MAANDEN = 24     # maanden om instellingen te kiezen
SEED = 42                  # zorgt dat je steeds hetzelfde resultaat krijgt
FACTOREN = ["mom_12_1", "high_52w", "rev_1m", "laag_vol", "laag_beta", "illiq"]
MODELLEN = ["score", "ridge", "lgbm"]

# Portefeuille
TOP = 0.20                 # koop de beste 20%
KOSTEN_BPS = 10            # 10 basispunten = 0,10% per transactie

# De 100 aandelen, per sector
UNIVERSUM = {
    "Technology": "AAPL MSFT NVDA ORCL CSCO INTC IBM QCOM TXN ADBE CRM AMD",
    "Communication": "GOOGL META NFLX DIS CMCSA VZ T TMUS",
    "Consumer Discretionary": "AMZN HD MCD NKE LOW SBUX TJX BKNG F GM",
    "Consumer Staples": "PG KO PEP WMT COST PM MO CL KMB TGT",
    "Health Care": "JNJ PFE MRK ABT LLY UNH AMGN BMY MDT GILD CVS TMO",
    "Financials": "JPM BAC WFC C GS MS AXP BLK SCHW USB PNC BRK-B",
    "Industrials": "BA CAT HON UPS UNP LMT GE MMM DE FDX EMR GD",
    "Energy": "XOM CVX COP SLB EOG OXY VLO PSX",
    "Utilities": "NEE DUK SO D AEP EXC",
    "Materials": "LIN SHW FCX NEM APD ECL",
    "Real Estate": "AMT PLD SPG O",
}
