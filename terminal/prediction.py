"""Will the stock rise or fall today? Simple classifiers, tested without look-ahead bias.

Every feature for day t is known at the close of day t-1. The models are trained only on days
before the ones they predict, and the scaling is learned from the same training days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = {
    "change": "Price change the day before",
    "volume": "Volume the day before, against its 20-day average",
    "rsi": "RSI (14 days)",
}
MODELS = {"logistic": "Logistic regression", "tree": "Decision tree"}
FIRST_TRAINING = 504  # days, two years
RETRAIN = 63          # days, one quarter


@dataclass(frozen=True)
class Prediction:
    probability: pd.DataFrame  # chance of a rise, one column per model, only unseen days
    rose: pd.Series            # what happened on the same days
    returns: pd.Series
    importance: pd.DataFrame   # what the last trained models lean on, one column per model
    latest: pd.Series          # chance of a rise on the next trading day, per model
    data_until: pd.Timestamp


def rsi(close: pd.Series, days: int = 14) -> pd.Series:
    """Relative strength index with Wilder's smoothing, from 0 to 100."""
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / days, min_periods=days).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / days, min_periods=days).mean()
    return (100 * gain / (gain + loss)).where(gain + loss > 0, 50.0).where(gain.notna())


def known_at_close(prices: pd.DataFrame) -> pd.DataFrame:
    """The features as they stand after the close of each day. Needs `Close` and `Volume`."""
    volume = prices["Volume"].astype(float)
    usual = volume.rolling(20).mean()
    return pd.DataFrame({
        "change": prices["Close"].pct_change(),
        "volume": np.log((volume + 1) / (usual + 1)),
        "rsi": rsi(prices["Close"]),
    })


def dataset(prices: pd.DataFrame, peek: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Features and the day's return. `peek` makes the classic mistake, to show what it does."""
    known = known_at_close(prices)
    features = known if peek else known.shift(1)  # day t only sees day t-1
    returns = prices["Close"].pct_change()
    valid = features.notna().all(axis=1) & returns.notna()
    return features[valid], returns[valid]


def _model(name: str):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression())
    # Shallow, with many days per leaf, so the tree cannot memorize noise.
    return DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=0)


def _importance(name: str, model) -> np.ndarray:
    size = np.abs(model[-1].coef_[0]) if name == "logistic" else model.feature_importances_
    return size / size.sum() if size.sum() > 0 else size


def predict(prices: pd.DataFrame, peek: bool = False) -> Prediction:
    """Retrain every quarter on all earlier days, and predict the quarter that follows."""
    x, returns = dataset(prices, peek)
    rose = returns > 0
    if len(x) < FIRST_TRAINING + 2 * RETRAIN:
        raise ValueError("The models need at least two and a half years of prices")
    chunks = []
    for start in range(FIRST_TRAINING, len(x), RETRAIN):
        unseen = x.iloc[start:start + RETRAIN]
        chunks.append(pd.DataFrame(
            {name: _model(name).fit(x.iloc[:start], rose.iloc[:start]).predict_proba(unseen)[:, 1]
             for name in MODELS}, index=unseen.index))
    final = {name: _model(name).fit(x, rose) for name in MODELS}
    now = known_at_close(prices).iloc[[-1]]
    probability = pd.concat(chunks)
    return Prediction(
        probability, rose[probability.index], returns[probability.index],
        pd.DataFrame({n: _importance(n, m) for n, m in final.items()}, index=list(FEATURES)),
        pd.Series({n: m.predict_proba(now)[0, 1] for n, m in final.items()}), prices.index[-1])


def evaluate(rose: pd.Series, probability: pd.Series, threshold: float = 0.5) -> dict[str, float]:
    """Precision: how often "up" was right. Recall: share of the rises found. F1: both in one."""
    up = probability >= threshold
    return {
        "precision": precision_score(rose, up, zero_division=np.nan),
        "recall": recall_score(rose, up, zero_division=np.nan),
        "f1": f1_score(rose, up, zero_division=np.nan),
        "accuracy": accuracy_score(rose, up),
        "auc": roc_auc_score(rose, probability) if rose.nunique() == 2 else np.nan,
        "days_up": float(up.mean()),
    }


def precision_gain(rose: pd.Series, probability: pd.Series, threshold: float = 0.5,
                   draws: int = 2000, block: int = 21) -> tuple[float, float]:
    """95% interval for precision minus the share of days that rose anyway.

    Resamples whole months, so dependence between nearby days is kept.
    """
    hit, up = rose.to_numpy(float), (probability >= threshold).to_numpy(float)
    size = len(hit)
    starts = np.random.default_rng(0).integers(0, size, (draws, -(-size // block)))
    days = ((starts[:, :, None] + np.arange(block)) % size).reshape(draws, -1)
    picked = up[days].sum(axis=1)
    usable = picked > 0
    if not usable.any():
        return float("nan"), float("nan")
    gain = ((hit * up)[days].sum(axis=1)[usable] / picked[usable]) - hit[days].mean(axis=1)[usable]
    low, high = np.percentile(gain, [2.5, 97.5])
    return float(low), float(high)


def strategy_returns(returns: pd.Series, probability: pd.Series, threshold: float = 0.5,
                     cost: float = 0.001) -> pd.Series:
    """Own the stock on days the model says up, otherwise cash without interest."""
    held = (probability >= threshold).astype(float)
    traded = held.diff().abs().fillna(held.iloc[0])
    return (1 + held * returns) * (1 - traded * cost) - 1
