"""Per-question statistics for conformal answer sets with abstention under KG updates (v2).

Stage 1 (this file, run where the data are): for every question, beam path search on the
calibration-time subgraph and on each updated subgraph; records per-question statistics for
three abstention signals. Stage 2 (analyze.py) does all splitting and calibration offline.

Signals (higher = more reason to abstain):
  cost_gap : best executable path cost now minus at calibration time (no snapshot needed beyond one number)
  prog     : 1 if the calibration-time top relation path no longer executes, else 0
  support  : 1 - |A1 & A0| / |A0|, A0 = answers of the calibration-time top path on the old graph,
             A1 = answers of the same path on the updated graph (answer-support re-check)
  support3 : the same over the union of the three cheapest calibration-time executable paths
"""
from __future__ import annotations

import random
import zlib

import numpy as np

from kgcp import index, execute, beam_paths, RelScorer, retract_answer_edges, drift_graph


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


def collect(name, recs, encode, max_hops, beam, kinds, dseeds=(0, 1, 2), temperature=0.05, log=print):
    import pandas as pd
    scorer = RelScorer(encode, temperature)
    rows = []
    for qi, r in enumerate(recs):
        starts = r["q_entity"]
        paths0 = beam_paths(r["adj0"], starts, r["qv"], scorer, max_hops, beam)
        exe0 = [(c, rels, ts) for c, rels, ts in paths0 if ts]
        exe0.sort(key=lambda x: x[0])
        top3 = [(rels, ts) for _, rels, ts in exe0[:3]]
        if exe0:
            best0, top0, A0 = exe0[0]
        else:
            best0, top0, A0 = np.inf, None, set()
        gold0 = set().union(*[execute(r["adj0"], starts, p) for p in r["prog"]])
        g0 = min((c for c, _, ts in paths0 if ts & gold0), default=np.inf)
        top_correct0 = bool(A0 & gold0)
        for kind, rates in kinds:
            for rate in rates:
                for ds in (dseeds if kind != "none" else (0,)):
                    drng = random.Random(_seed(r["id"], kind, rate, ds))
                    retracted = False
                    if kind == "none":
                        adj1 = r["adj0"]
                    elif kind == "target":
                        g1 = r["graph"]
                        if drng.random() < rate:
                            retracted = True
                            g1 = retract_answer_edges(g1, r["adj0"], starts, r["prog"], gold0)
                        adj1 = index(g1)
                    else:
                        adj1 = index(drift_graph(r["graph"], kind, rate, drng))
                    gold = set().union(*[execute(adj1, starts, p) for p in r["prog"]])
                    paths = paths0 if kind == "none" else beam_paths(adj1, starts, r["qv"], scorer, max_hops, beam)
                    best = min((c for c, _, ts in paths if ts), default=np.inf)
                    g = min((c for c, _, ts in paths if ts & gold), default=np.inf) if gold else np.inf
                    if top0 is not None:
                        A1 = execute(adj1, starts, top0)
                        prog_gap = 0.0 if A1 else 1.0
                        sup_gap = 1.0 - len(A1 & A0) / len(A0)
                        old3 = set().union(*[ts for _, ts in top3])
                        kept3 = set().union(*[execute(adj1, starts, rels) & ts for rels, ts in top3])
                        sup3_gap = 1.0 - len(kept3) / len(old3)
                    else:
                        prog_gap = sup_gap = sup3_gap = 1.0
                    rows.append(dict(data=name, beam=beam, qid=r["id"], drift=kind, rate=rate, dseed=ds,
                                     answerable=bool(gold), retracted=retracted,
                                     best0=best0, g0=g0, top_correct0=top_correct0,
                                     best=best, gcost=g,
                                     cost_gap=(best - best0) if np.isfinite(best) and np.isfinite(best0) else np.inf,
                                     prog=prog_gap, support=sup_gap, support3=sup3_gap,
                                     n_edges=len(r["graph"])))
        if (qi + 1) % 500 == 0:
            log(f"{name} beam {beam}: {qi + 1}/{len(recs)}")
    return pd.DataFrame(rows)
