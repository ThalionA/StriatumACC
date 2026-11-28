"""Epoch changes on full vs equal-length windows (tom_cca sync, 2026-10-08).

Reads results/length_matched{suffix}.csv (``run_length_matched.py``) for every config
present and tests each transition's change, animals as n, two ways on the SAME cells:
``full`` (the windows as run_epochs fits them -- unequal lengths) and ``matched`` (the
longer window cut by whole trials to the shorter's length, mean of 40 draws). The
matched change is the one of record; full - matched is the length term.

  A. POOLED   per animal, median over its pairs of each window's value (as fig_gini.py),
              later - earlier epoch; exact Wilcoxon signed-rank. BH over the
              transitions x measures of one config.
  B. TRIANGLE per striatal pair, per animal later - earlier; BH over the three pairs
              within (config, transition, measure).
  C. TASK vs CONTROL  pooled matched naive -> expert change, task learners vs yoked
              controls, exact Mann-Whitney.

Writes results/length_matched_summary.csv and prints the pooled table.

Run:  python3 scripts/analyze_length_matched.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from striatum_tcca import config, paired_stats  # noqa: E402

RESULTS = config.RESULTS_DIR
CONFIGS = {"": "b25 canonical", "_posres": "b25 position removed",
           "_all": "b25 learners + non-learners", "_b10": "b10",
           "_control": "b25 yoked control"}
TRIANGLE = ("DMS-DLS", "DMS-ACC", "DLS-ACC")
MEASURES = ("cc1", "ifi", "gini_x", "gini_y", "gini_x_conn", "gini_y_conn",
            "gini_pearson_x", "gini_pearson_y")


def deltas(d: pd.DataFrame, measure: str, kind: str, pooled: bool) -> pd.Series:
    """later - earlier epoch per animal (pooled: median over pairs first) or per (animal, pair)."""
    col = f"{measure}_{kind}"
    keys = ["animal"] if pooled else ["animal", "pair"]
    first = d.transition.str.split("->").str[0]
    later = d.window != first
    v = d.assign(later=later).groupby(keys + ["later"])[col].median().unstack("later")
    return (v[True] - v[False]).dropna()


def test(x: pd.Series) -> dict:
    n, med, _, p = paired_stats.wilcoxon_signed(x.to_numpy())
    return {"n": int(n), "median": float(med), "n_down": int((x < 0).sum()), "p": float(p)}


def main():
    rows = []
    tables = {}
    for suffix, name in CONFIGS.items():
        path = RESULTS / f"length_matched{suffix}.csv"
        if not path.exists():
            print(f"[missing] {path.name}")
            continue
        d = pd.read_csv(path)
        tables[suffix] = d
        block = []
        for tr in d.transition.unique():
            dt = d[d.transition == tr]
            for m in MEASURES:
                f, mt = deltas(dt, m, "full", True), deltas(dt, m, "matched", True)
                tf, tm = test(f), test(mt)
                block.append({"config": name, "level": "pooled", "pair": "all", "transition": tr,
                              "measure": m, "n": tm["n"],
                              "delta_full": tf["median"], "p_full": tf["p"],
                              "delta_matched": tm["median"], "p_matched": tm["p"],
                              "n_down_matched": tm["n_down"],
                              "length_term": float((f - mt).median())})
        q = paired_stats.bh_q([r["p_matched"] for r in block])
        for r, qq in zip(block, q):
            r["q_matched"] = float(qq)
        rows += block
        for tr in d.transition.unique():
            dt = d[(d.transition == tr) & d.pair.isin(TRIANGLE)]
            for m in ("cc1", "ifi", "gini_x_conn", "gini_y_conn"):
                f_all, m_all = deltas(dt, m, "full", False), deltas(dt, m, "matched", False)
                trio = []
                for pair in TRIANGLE:
                    f = f_all.xs(pair, level="pair") if pair in f_all.index.get_level_values("pair") else pd.Series(dtype=float)
                    mt = m_all.xs(pair, level="pair") if pair in m_all.index.get_level_values("pair") else pd.Series(dtype=float)
                    tf, tm = test(f), test(mt)
                    trio.append({"config": name, "level": "pair", "pair": pair, "transition": tr,
                                 "measure": m, "n": tm["n"],
                                 "delta_full": tf["median"], "p_full": tf["p"],
                                 "delta_matched": tm["median"], "p_matched": tm["p"],
                                 "n_down_matched": tm["n_down"],
                                 "length_term": float((f - mt).median()) if len(mt) else np.nan})
                q = paired_stats.bh_q([r["p_matched"] for r in trio])
                for r, qq in zip(trio, q):
                    r["q_matched"] = float(qq)
                rows += trio

    if "" in tables and "_control" in tables:
        for m in MEASURES:
            t = deltas(tables[""][tables[""].transition == "naive->expert"], m, "matched", True)
            c = deltas(tables["_control"][tables["_control"].transition == "naive->expert"], m,
                       "matched", True)
            p = stats.mannwhitneyu(t, c, method="exact").pvalue if len(t) and len(c) else np.nan
            rows.append({"config": "task vs control", "level": "pooled", "pair": "all",
                         "transition": "naive->expert", "measure": m,
                         "n": f"{len(t)} vs {len(c)}", "delta_matched": float(t.median() - c.median()),
                         "p_matched": float(p)})

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "length_matched_summary.csv", index=False)
    pd.set_option("display.width", 200)
    show = out[out.level == "pooled"][["config", "transition", "measure", "n", "delta_full",
                                       "p_full", "delta_matched", "p_matched", "q_matched",
                                       "length_term"]]
    print(show.round(4).to_string(index=False))
    print(f"\nwrote length_matched_summary.csv ({len(out)} rows)")


if __name__ == "__main__":
    main()
