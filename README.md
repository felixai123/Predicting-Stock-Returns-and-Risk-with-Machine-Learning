# Rendement en risico van aandelen voorspellen met machine learning

**Vraag:** kan machine learning het rendement en het risico van aandelen beter voorspellen dan een simpele methode?

**Antwoord:** rendement niet aantoonbaar, risico wel. Bij risico was een gewone lineaire regressie iets beter dan LightGBM.

## Resultaat 1: rendement
Over 130 maanden (2016 tot en met 2026) was de voorspelkracht (IC) van ridge en LightGBM ongeveer 0. Alle 100 aandelen kopen gaf de beste verhouding tussen rendement en risico.

| Model | Gem. IC | t-waarde | Rendement per jaar | Sharpe (rf = 0) | Max. drawdown | Omzet per maand |
| --- | --- | --- | --- | --- | --- | --- |
| Universum | - | - | 16,6% | 1,08 | -26,0% | 3% |
| Simpele score | -0,034 | -1,37 | 10,0% | 0,77 | -21,0% | 28% |
| Ridge | 0,000 | 0,01 | 17,9% | 0,83 | -39,5% | 32% |
| LightGBM | -0,001 | -0,10 | 15,1% | 0,86 | -28,6% | 50% |

![Vermogensontwikkeling](figuren/vermogen.png)

Resultaten zijn na kosten. Ridge haalde iets meer rendement dan het universum, maar met een volatiliteit van 23,3% tegen 15,4%.

## Resultaat 2: sectorneutraal
Het gewone model gokte op sectoren. Door elk aandeel alleen met zijn eigen sector te vergelijken, ging de Sharpe van ridge van 0,83 naar 1,11 en de IC van 0,000 naar 0,017 (t = 1,48). Dat verschil is niet statistisch aangetoond.

## Resultaat 3: risico

| Model | Fout | Beter dan vorige maand | IC |
| --- | --- | --- | --- |
| Volatiliteit van vorige maand | 0,188 | - | 0,523 |
| Lineaire regressie | 0,138 | 27% | 0,624 |
| LightGBM | 0,145 | 23% | 0,625 |

![Risico](figuren/risico.png)

Beide modellen waren aantoonbaar beter dan de simpele regel (t = -5,21 en -4,35). Lineaire regressie was iets beter dan LightGBM (t = 3,00). Rustige aandelen meer gewicht geven verlaagde de volatiliteit van 15,4% naar 14,7%, maar ook het rendement. De Sharpe daalde licht, van 1,08 naar 1,04.

## Robuustheid van resultaat 1
- **IC-verschil met de simpele score (95%-interval):** ridge -0,025 tot 0,103, LightGBM -0,010 tot 0,078. Beide intervallen bevatten 0.
- **Kosten:** het kleine voordeel van ridge ten opzichte van het universum verdwijnt bij ongeveer 50 basispunten, dat van LightGBM al onder de 5.
- **Portefeuillegrootte:** met 10%, 20% of 30% van de aandelen blijft het beeld hetzelfde.
- **Placebotest:** met gehusselde rendementen ligt de IC tussen -0,010 en 0,009, dus dicht bij 0 zoals verwacht.
- **Look-ahead-test:** factoren veranderen niet als latere koersen worden weggelaten.

## Aanpak
- **Data:** ongeveer 100 grote Amerikaanse aandelen, dagkoersen vanaf 2010 (Yahoo Finance), opgeslagen in SQLite.
- **Factoren:** momentum, afstand tot 52-weeks high, omkering, volatiliteit, beta en illiquiditeit.
- **Validatie:** walk-forward per jaar vanaf 2016. Een model ziet alleen rendementen die op dat moment al bekend waren.
- **Backtest:** maandelijks de beste 20%, gelijkgewogen, handel een dag na het signaal, 10 basispunten kosten per verhandelde dollar.

## Zelf draaien
    pip install -r requirements.txt
    python stap1_download.py
    python stap2_controle.py
    python stap3_factoren.py
    python test_lookahead.py
    python stap4_modellen.py
    python stap5_backtest.py
    python stap6_robuustheid.py
    python stap7_sectorneutraal.py
    python stap8_risico.py

## Beperkingen
- **Survivorship bias:** het universum bestaat uit bedrijven die vandaag groot zijn. Absolute rendementen zijn daardoor te hoog. Ik vergelijk daarom met hetzelfde universum.
- Alleen koers- en volumefactoren, geen historische fundamentele data.
- Ongeveer 100 aandelen in een land, dus beperkte statistische zekerheid.
- De intervallen zijn breed: een klein voordeel van machine learning is niet aangetoond, maar ook niet uitgesloten.
- Meerdere varianten getest, dus een goed resultaat kan ook toeval zijn.

De code is gemaakt met hulp van een AI-assistent (Claude).

Studieproject, geen beleggingsadvies.
