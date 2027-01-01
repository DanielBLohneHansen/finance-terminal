"""Explain a portfolio in plain language.

The optimizer makes every decision. The AI only receives the finished numbers and
puts them into words, and `unsupported_numbers` checks that it did not invent any.
The AI is an open model that runs for free on your own machine through Ollama
(https://ollama.com). Without it, a rule-based explanation is written from the same numbers.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd
import requests

from terminal.local_ai import HOST, MODEL

SYSTEM = """You explain investment portfolios to a reader who knows basic finance.

You get a JSON object with the finished result of a portfolio optimizer. Explain why
the portfolio looks the way it does. Write in English, in 250 words or less, as
Markdown with these three short sections: the overall idea, why the largest positions
were chosen, and why other assets were left out or what the main weakness is.

Rules:
- Use only numbers that appear in the JSON, written with the same decimals. Do not
  calculate new ones.
- Explain causes with the data given: expected return, volatility, correlation with the
  portfolio, share of risk, and required return (what the asset must earn to pay for the
  risk it adds). Do not add news, company facts or forecasts.
- Only the max_sharpe strategy uses expected return to choose weights. blend averages
  max_sharpe with five methods that only look at risk.
- If tested_on_unseen_data is present, say in one sentence how the strategy did against
  equal weight. If the interval for the Sharpe difference contains zero, say that the
  difference is uncertain.
- "at_cap" means the maximum weight stopped the model from buying more.
- Expected returns are estimates from history, not promises. Do not give advice."""


@dataclass
class Explanation:
    text: str
    source: str  # "ai" or "rules"
    unsupported: list[str] = field(default_factory=list)
    note: str = ""


def build_facts(
    strategy: str, metrics: dict, assets: pd.DataFrame, rf: float, max_weight: float,
    benchmark: dict, tested: dict | None = None,
) -> dict:
    """Collect everything the explanation may use. Percentages have one decimal."""

    def pct(x: float) -> float:
        return round(100 * float(x), 1) + 0.0  # + 0.0 turns -0.0 into 0.0

    def summary(m: dict) -> dict:
        return {
            "expected_return_pct": pct(m["return"]),
            "volatility_pct": pct(m["volatility"]),
            "sharpe": round(m["sharpe"], 2),
            "diversification_ratio": round(m["diversification_ratio"], 2),
            "effective_holdings": round(m["effective_holdings"], 1),
        }

    facts = {
        "strategy": strategy,
        "risk_free_rate_pct": pct(rf),
        "max_weight_pct": pct(max_weight),
        "portfolio": summary(metrics),
        "equal_weight_portfolio": summary(benchmark),
        "number_of_assets": len(assets),
        "number_held": int((assets["status"] != "excluded").sum()),
        "assets": [
            {
                "ticker": str(ticker),
                "status": row["status"],
                "weight_pct": pct(row["weight"]),
                "share_of_risk_pct": pct(row["risk_share"]),
                "expected_return_pct": pct(row["expected_return"]),
                "required_return_pct": pct(row["required_return"]),
                "volatility_pct": pct(row["volatility"]),
                "correlation_with_portfolio": round(float(row["correlation"]), 2),
            }
            for ticker, row in assets.iterrows()
        ],
    }
    if tested:
        facts["tested_on_unseen_data"] = {
            name: {
                "score_0_to_100": round(float(m["total"])),
                "sharpe": round(float(m["sharpe"]), 2),
                "annual_return_pct": pct(m["annual_return"]),
                "largest_fall_pct": pct(m["max_drawdown"]),
            }
            for name, m in tested["strategies"].items()
        } | {
            "sharpe_difference_from_equal_weight": {
                k: round(float(v), 2) + 0.0 for k, v in tested["difference"].items()
            }
        }
    return facts


def unsupported_numbers(text: str, facts: dict) -> list[str]:
    """Return numbers in the text that do not match any number in the facts."""
    known: list[float] = []

    def collect(value):
        if isinstance(value, dict):
            for v in value.values():
                collect(v)
        elif isinstance(value, list):
            for v in value:
                collect(v)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            known.append(abs(float(value)))

    collect(facts)
    # Tickers such as 7203.T contain digits that are not claims.
    for asset in facts["assets"]:
        text = re.sub(rf"(?<!\w){re.escape(asset['ticker'])}(?!\w)", " ", text)
    text = re.sub(r"(?m)^\s*\d+\.\s", " ", text)  # numbered lists
    bad = []
    for token in re.findall(r"\d+(?:[.,]\d+)?", text):
        decimals = len(re.split(r"[.,]", token)[1]) if re.search(r"[.,]", token) else 0
        value = float(token.replace(",", "."))
        tolerance = 0.5 * 10**-decimals + 1e-9
        if not any(abs(value - k) <= tolerance for k in known):
            bad.append(token)
    return list(dict.fromkeys(bad))


def explain_with_rules(facts: dict) -> str:
    """Deterministic explanation, used when no AI is available."""
    p, eq, strategy = facts["portfolio"], facts["equal_weight_portfolio"], facts["strategy"]
    held = [a for a in facts["assets"] if a["status"] != "excluded"]
    out = [a for a in facts["assets"] if a["status"] == "excluded"]

    tested = facts.get("tested_on_unseen_data")
    if tested:
        gap = tested["sharpe_difference_from_equal_weight"]
        uncertain = gap["low"] <= 0 <= gap["high"]

    def n2(x) -> str:
        return f"{x:.2f}"

    idea = {
        "max_sharpe": "earns the most expected return per unit of risk (highest Sharpe ratio)",
        "min_volatility": "fluctuates as little as possible, ignoring expected return",
        "risk_parity": "lets each stock carry about the same share of the risk",
        "max_diversification": "combines stocks that move as independently as possible",
        "hrp": "groups similar stocks and spreads the risk between the groups",
        "min_cvar": "has the smallest possible loss on the worst days",
        "blend": "is the average of six methods, so an error in one counts less",
        "equal_weight": "splits the money equally, with no optimization",
    }[strategy]
    lines = [
        f"**Main idea.** The portfolio {idea}. Expected return is {p['expected_return_pct']}% "
        f"with {p['volatility_pct']}% volatility, a Sharpe ratio of {n2(p['sharpe'])}. "
        f"An equal-weight portfolio gets {n2(eq['sharpe'])}.",
        "",
        "**Largest positions**",
    ]
    for a in held[:4]:
        cap = " The weight cap stopped the model from buying more." if a["status"] == "at_cap" else ""
        lines.append(
            f"- **{a['ticker']}** ({a['weight_pct']}%): expected return "
            f"{a['expected_return_pct']}%, volatility {a['volatility_pct']}%, correlation with "
            f"the portfolio {n2(a['correlation_with_portfolio'])}. "
            f"Carries {a['share_of_risk_pct']}% of the risk.{cap}"
        )
    if out and strategy == "max_sharpe":
        lines += ["", "**Why others were left out.** They are not expected to earn enough to "
                  "pay for the risk they add:"]
        lines += [
            f"- {a['ticker']}: expected {a['expected_return_pct']}%, "
            f"required {a['required_return_pct']}%"
            for a in sorted(out, key=lambda a: a["expected_return_pct"] - a["required_return_pct"])[:4]
        ]
    elif out:
        lines += ["", "**Why others were left out.** They fluctuate too much, or too much in "
                  "step with the rest, to lower the risk: "
                  + ", ".join(a["ticker"] for a in out) + "."]
    lines += [
        "",
        f"**Diversification.** {facts['number_held']} of {facts['number_of_assets']} stocks are "
        f"held, as concentrated as {p['effective_holdings']} equal positions. "
        "Expected returns are based on history and are uncertain.",
    ]
    if tested and strategy != "equal_weight":
        unsure = "not statistically certain" if uncertain else "statistically certain"
        lines += ["", f"**On data the model had not seen.** The strategy had a Sharpe ratio of "
                  f"{n2(tested[strategy]['sharpe'])}, against {n2(tested['equal_weight']['sharpe'])} "
                  f"for equal weight. The difference is {unsure}."]
    return "\n".join(lines)


def explain(facts: dict, use_ai: bool = True, post=requests.post,
            model: str = MODEL) -> Explanation:
    """Explain with a local model, or with rules if it is off or unavailable."""
    def rules(note: str = "") -> Explanation:
        return Explanation(explain_with_rules(facts), "rules", note=note)

    if not use_ai:
        return rules()
    try:
        response = post(f"{HOST}/api/chat", timeout=600, json={
            "model": model, "stream": False, "think": False,
            "options": {"temperature": 0, "num_ctx": 16_384},
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(facts, ensure_ascii=False)}]})
        if response.status_code == 404:
            return rules(f"Run `ollama pull {model}` first.")
        response.raise_for_status()
        answer = response.json()
        text = answer["message"]["content"].strip()
        # Small models sometimes wrap the answer in a code block.
        text = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", text)
    except requests.ConnectionError:
        return rules("Ollama is not running.")
    except (requests.RequestException, ValueError, KeyError) as exc:
        return rules(f"Ollama returned an error ({exc}).")
    if answer.get("done_reason") != "stop" or not text:
        return rules("The model gave no complete answer.")
    return Explanation(text, "ai", unsupported_numbers(text, facts))
