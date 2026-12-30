# Test: gebruiken de factoren geen koersen uit de toekomst?
import numpy as np

from config import FACTOREN
from stap3_factoren import laad_prijzen, maak_panel


def test_tot(koers, omzet, volledig, deel):
    # Knip de latere koersen weg en bereken alles opnieuw
    knipdag = koers.index[int(len(koers) * deel)]
    kort = maak_panel(koers.loc[:knipdag], omzet.loc[:knipdag])
    kort = kort.set_index(["date", "ticker"])

    # De factoren van toen horen hetzelfde te blijven
    zelfde_rijen = volledig.loc[kort.index]
    gelijk = np.allclose(kort[FACTOREN], zelfde_rijen[FACTOREN])
    assert gelijk, f"Look-ahead bias bij {knipdag.date()}"
    print(f"OK tot en met {knipdag.date()} ({len(kort)} rijen vergeleken)")


def main():
    koers, omzet = laad_prijzen()
    volledig = maak_panel(koers, omzet).set_index(["date", "ticker"])
    for deel in [0.4, 0.6, 0.8]:
        test_tot(koers, omzet, volledig, deel)


if __name__ == "__main__":
    main()
