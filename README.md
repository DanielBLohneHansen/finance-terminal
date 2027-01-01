# Finance Terminal

[Security](SECURITY.md) · [Study: does optimization help?](studies/study.md)

A dashboard for stocks, bonds, portfolios and acquisitions, inspired by professional finance terminals. Everything is free: open data sources, and AI that runs on your own machine.

![Dashboard](docs/dashboard.png)

## Get started

```bash
pip install -r requirements.txt
streamlit run app.py --server.address localhost   # only your own machine can open it
```

Type a company and a code in the field at the top, for example `EQNR.OL DCF`. The app opens with fictional demo companies, which work without internet. Choose **Real companies** at the top for live data.

| Code | Page |
| --- | --- |
| `HOME` | The four panels: news, risk-free rate, price and multiples |
| `CN` | News with sentiment, latest quarterly and annual report |
| `ML` | Machine learning: will the stock rise or fall, tested with precision and F1 |
| `WB` | Government yields and yield curves |
| `GP` | Price against other stocks and indices |
| `RV` | Multiples against similar companies, and a total score |
| `DCF` | WACC and DCF, and the growth today's price implies |
| `RISK` | Volatility, beta, VaR and market falls |
| `YAS` | Bond: yield to maturity, duration, credit spread |
| `DES` | Key figures, Altman Z, Merton and Piotroski |
| `PORT` | Portfolio: optimization with eight methods, Monte Carlo risk and a total score |
| `MA` | Acquisition: effect on earnings per share, value and your own portfolio |
| `EQS` | Ranking of acquisition targets |
| `PERF` | Cumulative return, largest fall and Sharpe ratio for every strategy, with sliders |
| `CDS` | Credit derivatives |

![Portfolio](docs/portfolio.png)

![Performance](docs/performance.png)

![Machine learning](docs/machine-learning.png)

![WACC and DCF](docs/dcf.png)

## Put it online

The app runs for free on [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud): choose this repository, the branch `main` and the file `app.py`, and Python 3.13 under advanced settings. No secrets are needed. The report reviews with Ollama only work on your own machine.

## Free AI

- **News sentiment:** [FinBERT](https://huggingface.co/ProsusAI/finbert), an open model trained on financial text. It is downloaded automatically the first time (about 110 MB). Norwegian stories are read with a word list, because FinBERT only knows English.
- **Report reviews and portfolio explanations:** an open language model in [Ollama](https://ollama.com). It is optional and set up like this:

  ```bash
  ollama pull gemma4:e4b   # about 7 GB. Choose another model with OLLAMA_MODEL
  ```

Neither needs a key, and nothing you read is sent off the machine. Numbers that are not found in the sources are flagged.

## Sources

| Data | Source |
| --- | --- |
| Prices, financials, media coverage | Yahoo Finance |
| Exchange filings and reports | Oslo Børs NewsWeb, SEC |
| Government yields | Norges Bank, US Treasury, ECB, OECD through FRED |
| Credit spread per rating | Damodaran, January 2026 |
| Equity risk premium | PwC, 2025 |

## Method

- **WACC:** CAPM. Beta is measured on weekly data over five years and adjusted one third towards 1.
- **DCF:** five years of growth that fades to the perpetual rate. Every assumption can be changed, and the app shows the growth today's price implies.
- **Bonds:** the yield is solved from the price. The spread is compared with the spread for the estimated rating.
- **Total score:** 0–100 from credit, valuation, profitability, growth and news. The weights are judgement and are in `screener/score.py`.
- **Acquisition and portfolio:** a bid splits synergies and premium between the owners of the buyer and the target. The effect is weighted with what you own.
- **Optimization:** risk is estimated with EWMA and Ledoit-Wolf, where recent prices count most. Expected return is the average across the stocks, adjusted slightly for momentum. The methods are tested forward in time on data they have not seen.

### Can a simple model predict up or down?

Logistic regression and a decision tree from scikit-learn guess whether the stock rises today.

- **Features:** the price change the day before (moves can reverse or continue), volume against its 20-day average (how many are behind the move) and RSI (the last weeks in one number).
- **No look-ahead bias:** every feature is from the day before. The models train only on earlier days and are retrained every quarter, and the scaling is learned from the same training days. A test changes the future and checks that earlier predictions stay the same.
- **Result:** on Equinor, DNB, Mowi and Apple from 2019 to 2026, precision was 52–54%, against 51–53% of days that rose anyway. None of the eight differences is statistically certain. `ML` also shows what happens if the model is allowed to peek: a result that is too good to be true.

### Does optimization help?

Partly. The models were chosen on US stocks up to 2010, and then tested on newer data and two other markets. [The full test](studies/study.md) shows that risk is estimated better; on Oslo Børs, for example, the error fell from 32% to 26%. Returns are still almost impossible to forecast, and no method beats equal weight with statistical certainty.

Run the test again with `python studies/compare_methods.py`. It also needs `pip install skfolio`.

## Related projects

- **Finance case studies:** presentations of four cases, Silicon Valley Bank, Blackstone and Citigroup, AIG, and Ocean Carriers.
- **Funding risk model:** the numbers behind the Blackstone and SVB cases.

## Limitations

- There is no open source for corporate bond prices, so coupon and price are typed in.
- The rating is estimated from the interest coverage, not given by an agency.
- Yahoo data can be delayed or wrong. CN shows whether the main figures are found in the latest report.
- The tests use companies that exist today, so the returns are too high.
- Small language models can misunderstand. Read the source before you use a finding.

## Tests

```bash
pytest
```

Made for learning, not investment advice.
