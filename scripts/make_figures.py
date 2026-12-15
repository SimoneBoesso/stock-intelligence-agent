"""Build the README results figure from the forecast registry.

Reads data/processed/forward_forecasts.parquet and writes
docs/figures/results.png: hit rate of the LLM vs naive baselines,
per mode (forward / backfill) and variant (news / news_metrics),
on resolved rows only. Re-run after forward_resolve.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
FORECASTS_FILE = BASE_DIR / "data" / "processed" / "forward_forecasts.parquet"
OUT_FILE = BASE_DIR / "docs" / "figures" / "results.png"

# Categorical slots 1-3 of the validated reference palette (light mode).
COLORS = {"LLM": "#257de0", "Always up": "#f47230", "Logistic (metrics)": "#00b894"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["mode"] = df.get("mode", pd.Series("forward", index=df.index)).fillna("forward")
    df["variant"] = df.get("variant", pd.Series("news", index=df.index)).fillna("news")
    done = df[df["label"].notna()]
    rows = []
    for (mode, variant), g in done.groupby(["mode", "variant"]):
        row = {
            "group": f"{mode} · {variant}\n(n={len(g)} resolved)",
            "LLM": (g["pred"] == g["label"]).mean(),
            "Always up": (g["label"] == "up").mean(),
        }
        if "logreg_pred" in g and g["logreg_pred"].notna().any():
            both = g[g["logreg_pred"].notna()]
            row["Logistic (metrics)"] = (both["logreg_pred"] == both["label"]).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame) -> None:
    series = [c for c in COLORS if c in table.columns and table[c].notna().any()]
    n_groups, n_series = len(table), len(series)
    bar_h = 0.8 / n_series
    fig, ax = plt.subplots(figsize=(8, 1.2 + 1.1 * n_groups), dpi=150)
    for i, name in enumerate(series):
        for j, value in enumerate(table[name]):
            if pd.isna(value):
                continue
            y = j + (i - (n_series - 1) / 2) * bar_h
            ax.barh(y, value, height=bar_h - 0.04, color=COLORS[name], label=name if j == 0 else None)
            ax.text(value + 0.01, y, f"{value:.0%}", va="center", fontsize=9, color=TEXT)
    ax.axvline(0.5, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.505, n_groups - 0.45, "coin flip", ha="left", va="bottom", fontsize=8, color=TEXT_2)
    ax.set_yticks(range(n_groups), table["group"], fontsize=9, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.tick_params(axis="x", colors=TEXT_2, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("Hit rate on resolved forecasts (30-trading-day excess return vs SPY)",
                 fontsize=10, color=TEXT, loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=n_series, frameon=False, fontsize=8,
              handlelength=1.2, borderaxespad=0.2)
    fig.tight_layout()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FILE)
    print(f"Saved {OUT_FILE}")


def main() -> None:
    table = summarize(pd.read_parquet(FORECASTS_FILE))
    if table.empty:
        raise SystemExit("No resolved forecasts yet.")
    print(table.to_string(index=False))
    plot(table)


if __name__ == "__main__":
    main()
