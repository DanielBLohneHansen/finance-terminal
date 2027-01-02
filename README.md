# LH Markets

[Security](SECURITY.md) · [Study: does optimization help?](studies/study.md) · [Study: does it help to train on decisions?](studies/decision.md)

A finance terminal for stocks, bonds, portfolios and acquisitions, inspired by professional finance terminals. Everything is free: open data sources, and AI that runs on your own machine.

![Dashboard](docs/dashboard.png)

The screen is locked, as in a trading terminal: the page stands still, and long content is in tabs or scrolls inside its own panel. On a phone, swipe sideways between the four panels.

## Get started

```bash
pip install -r requirements.txt
streamlit run app.py --server.address localhost   # only your own machine can open it
```

Start typing a company name at the top, such as *Tomra*, and choose from the suggestions. About 500 companies are suggested, among them most of Oslo Børs. Anything else is looked up at Yahoo Finance when you press Enter. A ticker and a page code also work: `TOM.OL DCF`. **Demo** shows fictional companies.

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
| `PORT` | Portfolio: optimization with eight methods, Smart Predict-then-Optimize, Monte Carlo risk and a total score |
| `MA` | Acquisition: effect on earnings per share, value and your own portfolio |
| `EQS` | Ranking of acquisition targets |
| `PERF` | Cumulative return, largest fall and Sharpe ratio for every strategy, with sliders |
| `CDS` | Credit derivatives |

![Portfolio](docs/portfolio.png)

![Performance](docs/performance.png)

![Machine learning](docs/machine-learning.png)

![WACC and DCF](docs/dcf.png)

## Put it online

The app runs for free on [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud): choose this repository, the branch `main` and the file `app.py`, and Python 3.13 under advanced settings. No secrets are needed. It stays below the 690 MB of memory that is guaranteed there. An app nobody has opened for 12 hours goes to sleep, and the next visitor wakes it with a button. The report reviews with Ollama only work on your own machine.

## Free AI

- **News sentiment:** [FinBERT](https://huggingface.co/ProsusAI/finbert), an open model trained on financial text. It is downloaded automatically the first time (about 110 MB), and only held in memory while it reads. Until it is ready, a word list is used. Norwegian stories are read with a word list, because FinBERT only knows English.
- **Report reviews and portfolio explanations:** an open language model in [Ollama](https://ollama.com). It is optional and set up like this:

  ```bash
  ollama pull gemma4:e4b   # about 7 GB. Choose another model with OLLAMA_MODEL
  ```

Neither needs a key, and nothing you read is sent off the machine. Numbers that are not found in the sources are flagged.

## Sources

| Data | Source |
| --- | --- |
| Prices, financials, media coverage | Yahoo Finance |
| Exchange rates | Norges Bank |
| Exchange filings and reports | Oslo Børs NewsWeb, SEC |
| Government yields | Norges Bank, US Treasury, ECB, OECD through FRED |
| Credit spread per rating | Damodaran, January 2026 |
| Equity risk premium | PwC, 2025 |

### When a source is down

Free sources sometimes refuse requests, above all from shared servers. The app then goes down this list, and tells you when it shows a saved copy and from which day:

1. Yahoo Finance's open addresses, on two servers. They need no key or login.
2. The `yfinance` library.
3. The last copy the app saved on its own machine.
4. For yields and exchange rates: the open data in `saved/`, which needs no internet. Refresh it with `python tools/save_snapshot.py`.

A source that is slow is not waited for when there is a copy. If no source has prices on the first visit, the app opens with fictional companies and says so. `python tools/save_snapshot.py --prices` also saves prices and accounts for 42 companies on your own machine. Git leaves them out, because Yahoo data is meant for personal use.

Exchange rates come from Norges Bank before Yahoo. News comes from Oslo Børs and Yahoo separately, so one is enough.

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

Run the tests again with `python studies/compare_methods.py` and `python studies/decision_learning.py`. They also need `pip install skfolio`.

### Does it help to train on decisions?

Most models first forecast returns as accurately as possible and then build a portfolio. **Smart Predict-then-Optimize** trains the forecast on how good the portfolio becomes instead. `PORT` → **SPO** compares the two on the stocks you choose. The code is in `portfolio_optimizer/decision.py`, written from the paper without a deep learning library, and the tests check the gradient and that the loss really is an upper limit.

- **On invented stocks with a real pattern**, it works: SPO finds the pattern, and does best when the model is too simple for it.
- **On real prices**, it does not pay. In three markets SPO was never certainly better than two-stage learning or equal weight, and in funds it was certainly worse. The four facts about each stock say almost nothing about the next quarter, so SPO makes bets on noise. [The full test](studies/decision.md)

## Related projects

- **Finance case studies:** presentations of four cases, Silicon Valley Bank, Blackstone and Citigroup, AIG, and Ocean Carriers.
- **Funding risk model:** the numbers behind the Blackstone and SVB cases.

## Limitations

- There is no open source for corporate bond prices, so coupon and price are typed in.
- The rating is estimated from the interest coverage, not given by an agency.
- Yahoo data can be delayed or wrong, and is meant for personal use. The repository has no copies of it. CN shows whether the main figures are found in the latest report.
- The tests use companies that exist today, so the returns are too high.
- Small language models can misunderstand. Read the source before you use a finding.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Made for learning, not investment advice.
