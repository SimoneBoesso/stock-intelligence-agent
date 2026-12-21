import pandas as pd

def build_forecast_prompt(
    ticker: str,
    forecast_date: str,
    news_df: pd.DataFrame,
    metrics: dict | None = None,
    filings_df: pd.DataFrame | None = None,
) -> str:
    """The forecast prompt. ``filings_df=None`` (retrieval versions without filings) gives
    exactly the original prompt; a DataFrame, even empty, adds a SEC FILINGS section."""

    news_lines = []
    for _, row in news_df.iterrows():
        news_lines.append(
            f"- [{row.get('published_at')}] {row.get('text', '')[:500]}\n"
            f"  source: {row.get('source', '')} | url: {row.get('url', '')}"
        )
    news_block = "\n".join(news_lines) if news_lines else "No news available before forecast_date."

    if metrics:
        metrics_block = "\n".join(f"- {k}: {v}" for k, v in metrics.items())
        sources_rule = (
            'sources must be URLs (or ids) taken from the NEWS section, or "METRICS" if you relied on the metrics.'
        )
    else:
        metrics_block = "No metrics provided."
        sources_rule = "sources must be URLs (or ids) taken from the NEWS section."

    if filings_df is not None:
        filing_lines = [
            f"- [{row.get('published_at')}] {row.get('text', '')[:1500]}\n"
            f"  source: {row.get('source', '')} | url: {row.get('url', '')}"
            for _, row in filings_df.iterrows()
        ]
        filings_block = "\n".join(filing_lines) if filing_lines else "No SEC filings available before forecast_date."
        sources_rule = sources_rule.replace("the NEWS section", "the NEWS or SEC FILINGS sections")
        filings_section = f"""
    SEC FILINGS (accepted by the SEC before {forecast_date}; use ONLY these):
    {filings_block}
"""
    else:
        filings_section = ""

    prompt = f"""You are a financial research assistant for a demo system (not financial advice).

    Task: forecast the 30-day excess return direction of {ticker} vs SPY as of {forecast_date}.
    Labels: "up" (beats SPY) or "down" (lags SPY).

    METRICS:
    {metrics_block}

    NEWS (already filtered to published_at < {forecast_date}; use ONLY these):
    {news_block}
{filings_section}
    Rules:
    - Use only the news/metrics above. Do not invent facts or sources.
    - {sources_rule}
    - Respond with ONLY a JSON object with these fields:
    ticker, forecast_date, direction, confidence, rationale, sources
    - direction must be "up" or "down"
    - confidence must be a number between 0 and 1
    """
    if filings_df is not None:
        prompt = prompt.replace("Use only the news/metrics above", "Use only the news/filings/metrics above")
    return prompt
