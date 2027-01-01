import numpy as np
import pandas as pd
import pytest

from screener import demo
from terminal import prediction


def prices_from(returns, seed=1):
    index = pd.bdate_range("2020-01-01", periods=len(returns))
    volume = np.random.default_rng(seed).integers(1_000, 9_000, len(returns))
    return pd.DataFrame({"Close": 100 * np.cumprod(1 + returns), "Volume": volume}, index=index)


@pytest.fixture(scope="module")
def noise():
    return prices_from(np.random.default_rng(3).normal(0, 0.01, 1200))


def test_rsi_limits():
    up = pd.Series(np.arange(1.0, 40.0))
    assert prediction.rsi(up).iloc[-1] == 100
    assert prediction.rsi(up[::-1].reset_index(drop=True)).iloc[-1] == 0
    assert prediction.rsi(pd.Series(np.ones(40))).iloc[-1] == 50


def test_features_are_from_the_day_before(noise):
    x, returns = prediction.dataset(noise)
    day, before = x.index[100], noise.index[noise.index.get_loc(x.index[100]) - 1]
    assert x.loc[day, "change"] == pytest.approx(noise["Close"].pct_change()[before])
    assert returns[day] == pytest.approx(noise["Close"].pct_change()[day])


def test_changing_the_future_does_not_change_earlier_predictions(noise):
    cut = 900
    changed = noise.copy()
    changed.iloc[cut:] = changed.iloc[cut:].to_numpy()[::-1] * 3
    before, after = (prediction.predict(p).probability for p in (noise, changed))
    days = noise.index[:cut + 1]  # the prediction for the first changed day uses the day before
    shared = before.index.intersection(days)
    assert len(shared) > 300
    pd.testing.assert_frame_equal(before.loc[shared], after.loc[shared])


def test_no_signal_in_noise_but_peeking_looks_perfect(noise):
    honest, cheat = prediction.predict(noise), prediction.predict(noise, peek=True)
    for name in prediction.MODELS:
        assert prediction.evaluate(honest.rose, honest.probability[name])["auc"] < 0.57
        assert prediction.evaluate(cheat.rose, cheat.probability[name])["precision"] > 0.95
        low, high = prediction.precision_gain(honest.rose, honest.probability[name])
        assert low < 0.02 and high > -0.02


def test_a_real_pattern_is_found():
    rng = np.random.default_rng(5)
    returns = np.zeros(1500)
    for i in range(1, 1500):
        returns[i] = -0.6 * returns[i - 1] + rng.normal(0, 0.01)
    result = prediction.predict(prices_from(returns))
    for name in prediction.MODELS:
        assert prediction.evaluate(result.rose, result.probability[name])["precision"] > 0.6
        assert prediction.precision_gain(result.rose, result.probability[name])[0] > 0
        assert result.importance[name].idxmax() == "change"


def test_scores_match_a_hand_count():
    rose = pd.Series([True, True, False, False, True])
    chance = pd.Series([0.9, 0.4, 0.8, 0.1, 0.7])
    s = prediction.evaluate(rose, chance)
    assert (s["precision"], s["recall"], s["f1"]) == pytest.approx((2 / 3, 2 / 3, 2 / 3))
    assert s["accuracy"] == pytest.approx(0.6)


def test_strategy_pays_for_every_trade():
    returns, chance = pd.Series([0.10, 0.10, 0.10]), pd.Series([1.0, 1.0, 0.0])
    got = prediction.strategy_returns(returns, chance, cost=0.01)
    assert list(got) == pytest.approx([1.1 * 0.99 - 1, 0.10, -0.01])


def test_short_history_is_refused():
    with pytest.raises(ValueError, match="two and a half years"):
        prediction.predict(prices_from(np.full(300, 0.001)))


def test_demo_volume_is_stable():
    pd.testing.assert_frame_equal(demo.price_and_volume("NFI.DEMO"), demo.price_and_volume("NFI.DEMO"))
