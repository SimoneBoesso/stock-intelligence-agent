"""The dossier: the one text bull, bear and judge read. Only facts that passed the checks, with their ids."""

from __future__ import annotations

from stock_intelligence.agents.sources import Claim
from stock_intelligence.fundamentals import Fundamentals
from stock_intelligence.fundamentals.valuation import valuation_facts


def _claims(claims: list[Claim], cited: dict, dated: bool = False) -> str:
    lines = []
    for c in claims:
        when = f" ({cited[c.source]['published']})" if dated else ""
        lines.append(f"- [{c.source}]{when} {c.text} Quote: \"{c.quote}\"")
    return "\n".join(lines) or "- (none passed the checks)"


def build_dossier(company: str, ticker: str, f: Fundamentals, quality, filings_cited: dict, quality_claims,
                  news, web_cited: dict, news_claims) -> str:
    v = f.valuation
    method = {"owner_earnings_dcf": "discounted owner earnings", "book_value": "book value times justified multiple",
              "none": "no estimate possible"}[v.method]
    parts = [
        f"COMPANY: {company} ({ticker}), {f.industry}. Yardstick: {f.kind}.",
        *(f"Warning: {w}" for w in f.warnings),
        f"\nVALUATION (code; method: {method})",
        *(fact.text() for fact in valuation_facts(v)),
        "\nMETRICS (code, ten fiscal years)\n" + "\n".join(m.text() for m in f.metrics),
    ]
    if quality is not None:
        parts += [f"\nFILINGS (analyst; moat: {quality.moat}, predictability: {quality.predictability})",
                  f"Summary (not checked: cite the ids below, not the summary): {quality.summary}",
                  _claims(quality_claims, filings_cited)]
    if news is not None:
        parts += ["\nRECENT NEWS (researcher)",
                  f"Summary (not checked: cite the ids below, not the summary): {news.summary}",
                  _claims(news_claims, web_cited, True)]
    return "\n".join(parts)
