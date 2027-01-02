# Does it help to train on decisions?

**Two-stage** learns to forecast returns with the smallest possible error, and then builds a portfolio. **SPO** (Smart Predict-then-Optimize) uses the same features and the same linear model, but is trained on how good the portfolio becomes. The only thing tuned is how hard each model is held back, and that was chosen on US stocks up to 2010: 0.03 for SPO and 100 for two-stage. Everything below is tested on data that was not used for the choice, after a trading cost of 0.10%.

**Result:** SPO is compared with two-stage and equal weight in three markets, six comparisons. It is certainly better in 0 and certainly worse in 2. The rest are not certain. Two-stage was held back so hard that it is almost the same as Minimum risk: on its own, least squares found nothing worth betting on.

## US stocks

2010-01-04 – 2022-12-28

| Method | Sharpe | Difference from equal weight (95%) | Annual return | Volatility | Average return on the worst 5% of days | Largest fall | Turnover per year |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SPO | 0.66 | -0.18 (-0.46 to 0.09) | 12.3% | 16.9% | -2.5% | -26.1% | 157% |
| Two-stage | 0.73 | -0.10 (-0.39 to 0.21) | 11.9% | 14.0% | -2.1% | -28.2% | 52% |
| Minimum risk | 0.73 | -0.10 (-0.40 to 0.22) | 11.9% | 14.0% | -2.1% | -28.2% | 52% |
| Equal weight | 0.83 | – | 16.1% | 17.4% | -2.6% | -31.3% | 17% |

SPO against two-stage: a difference in Sharpe ratio of -0.08 (-0.38 to 0.19).

| Per unseen quarter | Decision loss | Forecast error | Return ranking |
| --- | ---: | ---: | ---: |
| SPO | 17.04% | 13.0% | 0.00 |
| Two-stage | 16.78% | 13.0% | 0.02 |

| Average return per quarter | Quarters | SPO | Two-stage | Minimum risk | Equal weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rising | 26 | 6.7% | 5.9% | 5.8% | 9.9% |
| Sideways | 20 | 2.2% | 2.2% | 2.2% | 1.1% |
| Falling | 6 | -8.9% | -6.9% | -6.8% | -11.1% |

## Oslo Børs

2010-06-09 – 2026-12-30

| Method | Sharpe | Difference from equal weight (95%) | Annual return | Volatility | Average return on the worst 5% of days | Largest fall | Turnover per year |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SPO | 0.81 | -0.06 (-0.26 to 0.12) | 16.4% | 18.5% | -2.8% | -45.4% | 128% |
| Two-stage | 0.90 | 0.03 (-0.21 to 0.28) | 14.8% | 14.2% | -2.1% | -27.4% | 43% |
| Minimum risk | 0.91 | 0.04 (-0.21 to 0.29) | 14.9% | 14.2% | -2.1% | -26.9% | 42% |
| Equal weight | 0.87 | – | 16.8% | 17.3% | -2.6% | -34.8% | 18% |

SPO against two-stage: a difference in Sharpe ratio of -0.10 (-0.37 to 0.17).

| Per unseen quarter | Decision loss | Forecast error | Return ranking |
| --- | ---: | ---: | ---: |
| SPO | 12.93% | 11.7% | 0.00 |
| Two-stage | 12.67% | 11.6% | 0.01 |

| Average return per quarter | Quarters | SPO | Two-stage | Minimum risk | Equal weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rising | 30 | 10.7% | 8.2% | 8.2% | 10.2% |
| Sideways | 32 | 0.9% | 1.6% | 1.7% | 1.4% |
| Falling | 5 | -13.6% | -10.3% | -10.2% | -13.9% |

## Exchange-traded funds

2009-03-04 – 2026-12-30

| Method | Sharpe | Difference from equal weight (95%) | Annual return | Volatility | Average return on the worst 5% of days | Largest fall | Turnover per year |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SPO | 0.24 | -0.40 (-0.64 to -0.13) | 3.9% | 9.5% | -1.4% | -27.9% | 159% |
| Two-stage | 0.58 | -0.06 (-0.33 to 0.21) | 5.3% | 5.7% | -0.8% | -16.3% | 21% |
| Minimum risk | 0.58 | -0.06 (-0.32 to 0.21) | 5.3% | 5.7% | -0.8% | -16.2% | 21% |
| Equal weight | 0.64 | – | 8.2% | 10.0% | -1.5% | -21.0% | 9% |

SPO against two-stage: a difference in Sharpe ratio of -0.34 (-0.60 to -0.07).

| Per unseen quarter | Decision loss | Forecast error | Return ranking |
| --- | ---: | ---: | ---: |
| SPO | 5.88% | 5.7% | 0.04 |
| Two-stage | 5.31% | 5.7% | 0.02 |

| Average return per quarter | Quarters | SPO | Two-stage | Minimum risk | Equal weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rising | 12 | 5.0% | 4.0% | 4.0% | 8.1% |
| Sideways | 57 | 0.6% | 1.0% | 1.0% | 1.2% |
| Falling | 3 | -7.6% | -2.8% | -2.8% | -5.7% |

## Does the method work at all?

A check on invented stocks, where the features do explain returns. 20 draws of each kind, 150 quarters to learn from and 1,000 to test on.

| True pattern | Decision loss, SPO | Two-stage | No forecast | SPO best in |
| --- | ---: | ---: | ---: | ---: |
| Straight line, as the models assume | 0.13% | 0.16% | 20.64% | 60% |
| Curved (third power) | 1.23% | 1.26% | 11.65% | 60% |
| Very curved (fifth power) | 1.54% | 1.95% | 6.30% | 95% |

## How to read the tables

- **Decision loss** is how much worse the portfolio did than the best one in hindsight, after a charge for risk. This is what SPO tries to make small. Two-stage tries to make the forecast error small.
- **Return ranking** is the correlation between the forecast and the actual order. 0 is guessing.
- **Rising and falling** quarters are those when equal weight moved more than 5%. They are sorted after the fact.
- If an interval contains zero, the difference is not certain.
- The stocks are companies that exist today, so the returns are too high.

Method: Elmachtoub and Grigas, *Smart "Predict, then Optimize"*, Management Science, 2022.
