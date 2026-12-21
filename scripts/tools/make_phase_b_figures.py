"""Build the README figures of the phase B evaluation from the eval_independent outputs.

Reads data/processed/experiments/eval_<name>_preds.parquet for the runs below and writes:
    docs/figures/phase_b.png          hit rate and rank IC per retrieval version
    docs/figures/phase_b_rank_ic.png  rank IC of the news-only LLM on each of the 21 dates

    python scripts/tools/make_phase_b_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from eval_independent import attach_labels, overlap_lags  # noqa: E402

from stock_intelligence.config import EXPERIMENTS_DIR, FIGURES_DIR, LABELS_FILE, PRICES_FILE  # noqa: E402
from stock_intelligence.evaluation.scoring import complete_rows, p_up, rank_scores, summarize_ranks  # noqa: E402

RUNS = [  # (file name, label on the chart, trading days between dates)
    ("phase_b", "v1 vector\n7 dates", 30),
    ("phase_b_hybrid", "v2 hybrid\n7 dates", 30),
    ("phase_b_filings", "v3 hybrid + SEC filings\n7 dates", 30),
    ("phase_b10", "v1 vector\n21 dates (overlapping)", 10),
]
ARMS = {"llm_news": "LLM · news", "llm_news_metrics": "LLM · news + metrics"}
COLORS = {"llm_news": "#257de0", "llm_news_metrics": "#f47230"}  # categorical slots 1-2
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}  # keeps labels readable over lines


def load(name: str, labels: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame | None:
    path = EXPERIMENTS_DIR / f"eval_{name}_preds.parquet"
    if not path.exists():
        return None
    rows = attach_labels(pd.read_parquet(path), labels, prices)
    return complete_rows(rows, ["always_up", *ARMS])


def summary(runs: list[tuple[str, pd.DataFrame, int]]) -> pd.DataFrame:
    out = []
    for label, rows, step in runs:
        row = {"run": label, "always_up": (rows["label"] == "up").mean()}
        for arm in ARMS:
            row[f"hit_{arm}"] = (rows[f"pred_{arm}"] == rows["label"]).mean()
            ranks = summarize_ranks(arm, rank_scores(rows, p_up(rows[f"pred_{arm}"], rows[f"conf_{arm}"])),
                                    lags=overlap_lags(step))
            row[f"ic_{arm}"], row[f"t_{arm}"] = ranks.ic_mean, ranks.ic_t
        out.append(row)
    return pd.DataFrame(out)


def _style(ax) -> None:
    ax.tick_params(axis="x", colors=TEXT_2, labelsize=8)
    ax.tick_params(axis="y", length=0, labelsize=9, colors=TEXT)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def plot_versions(table: pd.DataFrame, out: Path) -> None:
    n = len(table)
    bar_h = 0.36
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 1.6 + 0.95 * n), dpi=150, sharey=True,
                                      gridspec_kw={"width_ratios": [1.15, 1]})
    for i, arm in enumerate(ARMS):
        for j, r in table.iterrows():
            y = j + (i - 0.5) * bar_h
            hit, ic = r[f"hit_{arm}"], r[f"ic_{arm}"]
            left.barh(y, hit, height=bar_h - 0.04, color=COLORS[arm], label=ARMS[arm] if j == 0 else None)
            left.text(hit + 0.008, y, f"{hit:.0%}", va="center", fontsize=8, color=TEXT, bbox=LABEL_BOX, zorder=5)
            right.barh(y, ic, height=bar_h - 0.04, color=COLORS[arm])
            right.text(ic - 0.006, y, f"{ic:+.2f} (t {r[f't_{arm}']:.1f})", va="center", ha="right",
                       fontsize=8, color=TEXT)
    for j, r in table.iterrows():  # reference: "always up" on the same rows
        left.plot([r["always_up"]] * 2, [j - 0.42, j + 0.42], color=TEXT, linewidth=1.6)
    left.text(table.iloc[-1]["always_up"] + 0.008, n - 1 + 0.42, "always up", fontsize=8, color=TEXT_2, va="bottom")
    left.set_xlim(0, 0.62)
    left.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    left.set_yticks(range(n), table["run"])
    left.invert_yaxis()
    left.set_title("Hit rate (direction vs SPY)", fontsize=10, color=TEXT, loc="left", pad=8)
    right.axvline(0, color=TEXT_2, linewidth=1)
    right.set_xlim(-0.32, 0.12)
    right.set_title("Rank IC (order of the 20 stocks; 0 = no skill)", fontsize=10, color=TEXT, loc="left", pad=8)
    for ax in (left, right):
        _style(ax)
    fig.suptitle("Phase B · 20 stocks · 30-trading-day excess return vs SPY · gpt-oss-20b",
                 x=0.01, y=0.985, ha="left", fontsize=9, color=TEXT_2)
    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=2, frameon=False, fontsize=8, handlelength=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out}")


def plot_dates(rows: pd.DataFrame, out: Path) -> None:
    per_date = rank_scores(rows, p_up(rows["pred_llm_news"], rows["conf_llm_news"]))
    per_date["date"] = pd.to_datetime(per_date["date"])
    mean = per_date["ic"].mean()
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=150)
    ax.bar(per_date["date"], per_date["ic"], width=9, color=COLORS["llm_news"])
    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.axhline(mean, color=TEXT, linewidth=1, linestyle=(0, (4, 3)))
    right_edge = per_date["date"].iloc[-1] + pd.Timedelta(days=10)
    ax.text(right_edge, mean, f"mean {mean:+.3f}", va="center", ha="left", fontsize=8, color=TEXT,
            bbox=LABEL_BOX)
    ax.set_xlim(per_date["date"].iloc[0] - pd.Timedelta(days=10), right_edge + pd.Timedelta(days=32))
    ax.set_ylabel("rank IC", fontsize=8, color=TEXT_2)
    ax.tick_params(axis="both", colors=TEXT_2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("LLM · news: rank IC on each forecast date (v1, every 10 trading days)",
                 fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out)
    print(f"Saved {out}")


def main() -> None:
    labels, prices = pd.read_parquet(LABELS_FILE), pd.read_parquet(PRICES_FILE)
    runs = [(label, rows, step) for name, label, step in RUNS if (rows := load(name, labels, prices)) is not None]
    if not runs:
        raise SystemExit(f"No eval_phase_b*_preds.parquet in {EXPERIMENTS_DIR}")
    table = summary(runs)
    print(table.round(3).to_string(index=False))
    plot_versions(table, FIGURES_DIR / "phase_b.png")
    dated = load("phase_b10", labels, prices)
    if dated is not None:
        plot_dates(dated, FIGURES_DIR / "phase_b_rank_ic.png")


if __name__ == "__main__":
    main()
