# Do better methods help?

The models were chosen on US stocks up to 2010. The choice was `momentum` for returns and `ewma` for risk (before: `shrunk` and `ledoit_wolf`). Everything below is tested on data that was not used for the choice, after a trading cost of 0.10%.

## Are the forecasts better?

| Market | Volatility error before | Now | Return ranking before | Now |
| --- | ---: | ---: | ---: | ---: |
| US stocks | 40% | 34% | 0.05 | 0.03 |
| Oslo Børs | 32% | 26% | 0.02 | 0.04 |
| Exchange-traded funds | 39% | 34% | 0.08 | 0.04 |

Volatility error is the average gap between forecast and actual volatility in the next quarter. Return ranking is the correlation between the forecast and the actual order: 0 is guessing, 1 is perfect.

## US stocks

20 stocks, 2010-01-04 – 2022-12-28

| Strategy | Score | Sharpe | Sharpe before | Difference from equal weight (95%) | Annual return | Volatility | Largest fall | Turnover per year |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Risk parity | 66 | 0.84 | 0.84 | 0.02 (-0.05 to 0.11) | 15.2% | 15.9% | -29.9% | 17% |
| Equal weight | 65 | 0.82 | 0.82 | – | 15.9% | 17.4% | -31.3% | 17% |
| Hierarchical risk parity | 62 | 0.81 | 0.81 | -0.01 (-0.16 to 0.15) | 13.9% | 15.0% | -28.1% | 44% |
| Blend of methods | 60 | 0.81 | 0.82 | -0.01 (-0.20 to 0.18) | 13.6% | 14.6% | -28.5% | 37% |
| Max diversification | 57 | 0.84 | 0.85 | 0.02 (-0.17 to 0.17) | 16.2% | 17.4% | -26.6% | 62% |
| Minimum risk | 55 | 0.73 | 0.66 | -0.09 (-0.39 to 0.22) | 11.9% | 14.0% | -28.2% | 52% |
| Max Sharpe | 53 | 0.73 | 0.79 | -0.09 (-0.39 to 0.20) | 12.2% | 14.5% | -28.0% | 75% |
| Minimum tail loss | 51 | 0.69 | 0.69 | -0.13 (-0.46 to 0.22) | 11.5% | 14.2% | -30.5% | 53% |

## Oslo Børs

14 stocks, 2010-06-09 – 2026-12-30

| Strategy | Score | Sharpe | Sharpe before | Difference from equal weight (95%) | Annual return | Volatility | Largest fall | Turnover per year |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Risk parity | 66 | 0.92 | 0.92 | 0.05 (-0.02 to 0.12) | 16.5% | 15.9% | -33.9% | 20% |
| Equal weight | 64 | 0.87 | 0.87 | – | 16.8% | 17.3% | -34.8% | 18% |
| Hierarchical risk parity | 64 | 0.91 | 0.93 | 0.04 (-0.09 to 0.18) | 15.7% | 15.1% | -32.7% | 33% |
| Blend of methods | 63 | 0.93 | 0.93 | 0.06 (-0.11 to 0.24) | 15.7% | 14.7% | -32.5% | 30% |
| Minimum risk | 62 | 0.91 | 0.87 | 0.04 (-0.21 to 0.29) | 14.9% | 14.2% | -26.9% | 42% |
| Max Sharpe | 62 | 0.96 | 0.87 | 0.09 (-0.16 to 0.34) | 15.9% | 14.4% | -28.9% | 53% |
| Max diversification | 60 | 0.94 | 0.98 | 0.07 (-0.10 to 0.24) | 16.7% | 15.6% | -37.5% | 43% |
| Minimum tail loss | 55 | 0.83 | 0.83 | -0.04 (-0.31 to 0.21) | 14.2% | 15.0% | -34.8% | 42% |

## Exchange-traded funds

11 funds, 2009-03-04 – 2026-12-30

| Strategy | Score | Sharpe | Sharpe before | Difference from equal weight (95%) | Annual return | Volatility | Largest fall | Turnover per year |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal weight | 70 | 0.64 | 0.64 | – | 8.2% | 10.0% | -21.0% | 9% |
| Risk parity | 69 | 0.63 | 0.60 | 0.00 (-0.18 to 0.18) | 6.4% | 7.0% | -19.1% | 13% |
| Blend of methods | 67 | 0.63 | 0.65 | 0.00 (-0.24 to 0.24) | 5.9% | 6.2% | -17.3% | 21% |
| Max Sharpe | 67 | 0.74 | 0.69 | 0.10 (-0.18 to 0.39) | 6.5% | 6.0% | -15.1% | 48% |
| Minimum tail loss | 65 | 0.63 | 0.63 | 0.00 (-0.28 to 0.29) | 5.8% | 5.9% | -15.9% | 18% |
| Minimum risk | 63 | 0.58 | 0.63 | -0.06 (-0.32 to 0.21) | 5.3% | 5.7% | -16.2% | 21% |
| Max diversification | 63 | 0.59 | 0.62 | -0.04 (-0.29 to 0.20) | 6.3% | 7.4% | -19.2% | 36% |
| Hierarchical risk parity | 61 | 0.47 | 0.56 | -0.16 (-0.44 to 0.12) | 4.9% | 6.3% | -18.8% | 26% |

## How to read the tables

- **Difference from equal weight** is the difference in Sharpe ratio. If the interval contains zero, the difference is not certain.
- **Sharpe before** is the same strategy with the old estimates.
- The stocks are companies that exist today, so the returns are too high. This applies less to the funds.
