"""Refresh the saved copies in `saved/`, the last resort when no source answers.

Run from the project folder: python tools/save_snapshot.py
Add --prices to save prices and accounts from Yahoo Finance too. They are for personal use,
so .gitignore keeps them out of the repository.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from screener import store, yahoo  # noqa: E402
from terminal import market, rates  # noqa: E402

TICKERS = ["EQNR.OL", "AKRBP.OL", "VAR.OL", "SUBC.OL", "TGS.OL", "DNB.OL", "STB.OL", "GJF.OL",
           "MING.OL", "MOWI.OL", "SALM.OL", "LSG.OL", "ORK.OL", "NHY.OL", "YAR.OL", "ELK.OL",
           "KOG.OL", "TOM.OL", "VEI.OL", "WAWI.OL", "TEL.OL", "VEND.OL", "TELIA.ST", "TEL2-B.ST",
           "NOD.OL", "ATEA.OL", "KIT.OL", "AKER.OL", "FRO.OL", "VOLV-B.ST", "NOVO-B.CO",
           "AAPL", "MSFT", "NVDA", "AVGO", "GOOGL", "META", "AMZN", "TSLA", "JPM", "XOM", "SHEL.L"]
YEARS = 6


def save(name: str) -> str | None:
    kind, what = name.split("-", 1)
    fetch = {"prices": yahoo._series, "company": yahoo.load_company, "fx": lambda c: yahoo.fx_history(c, "NOK"),
             "curve": rates.load_curve, "yield": rates.load_ten_year}[kind]
    try:
        fetch(what)
    except yahoo.DataError as error:
        return f"{name}: {error}"
    if name in store.SAVED:
        return f"{name}: no source answered"
    content, day = store.read(name)
    if "day" in content:  # a series: keep the last years, to save space
        first = (date.today().replace(day=1, year=date.today().year - YEARS)).isoformat()
        start = next((i for i, d in enumerate(content["day"]) if d >= first), 0)
        length = len(content["day"])
        content = {k: v[start:] if isinstance(v, list) and len(v) == length else v
                   for k, v in content.items()}
    store.write(store.BUNDLED, name, content, day)
    return None


def main() -> None:
    names = [f"fx-{c}" for c in ("USD", "EUR", "GBP", "SEK", "DKK", "JPY", "CHF")]
    names += [f"curve-{c}" for c in rates.CURVES] + [f"yield-{c}" for c in rates.MONTHLY]
    if "--prices" in sys.argv:
        names += [f"prices-{t}" for t in [*TICKERS, *market.INDICES]]
        names += [f"company-{t}" for t in TICKERS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        problems = [p for p in pool.map(save, names) if p]
    size = sum(p.stat().st_size for p in store.BUNDLED.glob("*.gz")) / 1e6
    print(f"Saved {len(names) - len(problems)} of {len(names)}, {size:.1f} MB in all")
    print(*problems, sep="\n")


if __name__ == "__main__":
    main()
