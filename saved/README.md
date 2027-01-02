# Saved open data

Used when a source does not answer. Everything here may be shared, with the source named:

| Files | Source |
| --- | --- |
| `curve-NO`, `fx-*` | Norges Bank |
| `curve-US` | US Treasury |
| `curve-EU` | European Central Bank |
| `yield-*` | OECD, through FRED |
| `companies.csv` | Names, tickers and sectors |

Refresh with `python tools/save_snapshot.py`. With `--prices`, prices and accounts from Yahoo Finance are also
saved. They are for personal use, so Git leaves those files out.
