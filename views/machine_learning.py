"""Machine learning: can yesterday's price, volume and RSI tell whether the stock rises today?"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from screener import charts
from screener.formatting import DASH, number, percent
from screener.yahoo import DataError
from terminal import prediction

from .common import active, chart, load_volume, metrics, percent_input

WHY = {
    "change": "Large moves sometimes reverse or continue the next day.",
    "volume": "A move on unusually high volume has more people behind it.",
    "rsi": "Sums up two to three weeks: above 70 is called overbought, below 30 oversold.",
}


@st.cache_data(ttl=3600, max_entries=30, show_spinner="Training the models …")
def run_models(prices: pd.DataFrame, peek: bool = False) -> prediction.Prediction:
    return prediction.predict(prices, peek)


def _share(value: float) -> str:
    return DASH if pd.isna(value) else percent(value)


def render() -> None:
    company = active()
    try:
        prices = load_volume(company.ticker)
        result = run_models(prices)
    except (ValueError, DataError) as error:
        st.info(str(error))
        return
    left, right = st.columns(2)
    name = left.selectbox("Model", list(prediction.MODELS), format_func=prediction.MODELS.get,
                          key="ml_model")
    threshold = percent_input(right, "Say up when the chance is at least (%)", 50.0, "ml_threshold",
                              low=30.0, high=70.0,
                              help="Higher gives fewer, but more confident, signals.")
    chance = result.probability[name]
    scores = prediction.evaluate(result.rose, chance, threshold)
    low, high = prediction.precision_gain(result.rose, chance, threshold)
    usual = float(result.rose.mean())
    metrics([
        ("Chance of a rise, next trading day", percent(float(result.latest[name]))),
        ("Precision", _share(scores["precision"])), ("F1 score", number(scores["f1"], 2)),
        ("Days that rose anyway", percent(usual)),
    ])
    if pd.isna(low):
        st.warning("The model never says up at this limit.")
    elif low > 0:
        st.success(f"**The signal beats the usual share of rising days**, by {number(100 * low, 1)} to "
                   f"{number(100 * high, 1)} percentage points (95% interval). Check other stocks before you trust it.")
    else:
        st.info("**No reliable signal.** Precision minus the usual share of rising days is between "
                f"{number(100 * low, 1, sign=True)} and {number(100 * high, 1, sign=True)} percentage points "
                "(95% interval). "
                "That is normal: easy patterns in prices are quickly traded away.")

    test, money, honest = st.tabs(["Test", "Would it have made money?", "Look-ahead bias"])
    always = pd.Series(1.0, index=chance.index)
    rows = [(label, prediction.evaluate(result.rose, result.probability[n], threshold))
            for n, label in prediction.MODELS.items()]
    rows.append(("Always say up", prediction.evaluate(result.rose, always)))
    left, right = test.columns([3, 2])
    left.markdown("**Test on days the models had not seen**")
    left.dataframe(pd.DataFrame([{
        "Model": label, "Precision": _share(s["precision"]), "Recall": _share(s["recall"]),
        "F1": number(s["f1"], 2), "Accuracy": _share(s["accuracy"]),
        "AUC": number(s["auc"], 2), "Days it said up": percent(s["days_up"], 0)}
        for label, s in rows]), hide_index=True, row_height=28)
    left.caption(f"{number(len(chance))} trading days, {chance.index[0]:%b %Y}–{chance.index[-1]:%b %Y}. "
                 "Always saying up gets a high F1 score because it finds every rise, so compare with "
                 "that row. AUC 0.50 is guessing.")
    right.markdown("**Features, and why they were chosen**")
    right.markdown("\n".join(
        f"- **{label}** ({percent(float(result.importance.loc[key, name]), 0)} of the model's weight). "
        f"{WHY[key]}" for key, label in prediction.FEATURES.items()))

    traded = prediction.strategy_returns(result.returns, chance, threshold)
    lines = pd.DataFrame({"model": traded, "hold": result.returns})
    chart(money, charts.price_lines((1 + lines).cumprod() * 100, {
        "model": f"{prediction.MODELS[name]}, after 0.1% per trade", "hold": "Own the stock all the time"},
        "Start = 100"), "stretch")
    money.caption("Owns the stock on days the model says up, otherwise cash without interest. Assumes "
               "trading at the closing price the signal is built on, which is slightly optimistic. "
               "Compare with other strategies in PERF.")

    with honest:
        st.markdown("- Every feature is moved one day, so today's prediction only sees yesterday's close.\n"
                    "- The models only train on days before the ones they predict, and train again every "
                    "quarter. Days are never shuffled.\n"
                    "- The scaling is learned from the training days, not from the whole history.\n"
                    "- Today's unfinished trading day is left out.")
        if st.toggle("Show what happens if the model peeks at today's price change", key="ml_peek"):
            cheat = run_models(prices, True)
            wrong = prediction.evaluate(cheat.rose, cheat.probability[name])
            st.error(f"Precision jumps from {_share(scores['precision'])} to "
                     f"**{_share(wrong['precision'])}**. A result that good is a sign of a mistake, "
                     "not of a good model.")
        st.caption(f"Prices up to {result.data_until:%d %b %Y}.")
