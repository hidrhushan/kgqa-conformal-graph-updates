"""Conformal answer sets with abstention for KG question answering under graph updates.

Input records: dict(id, question, q_entity: list, a_entity: list, graph: list of [h, r, t]).
Pipeline: relation-path scoring with a text encoder -> beam path search -> per-question
statistics on the calibration-time graph and on an updated graph -> four calibration rules.
"""
from __future__ import annotations

import collections
import random
import re

import numpy as np
from scipy.stats import binom

REV = "~"


def rel_text(r: str) -> str:
    inv = r.startswith(REV)
    r = r[1:] if inv else r
    words = re.sub(r"[._]+", " ", r).strip()
    return ("inverse of " + words) if inv else words


def index(graph):
    adj = collections.defaultdict(lambda: collections.defaultdict(set))
    for h, r, t in graph:
        adj[h][r].add(t)
        adj[t][REV + r].add(h)
    return adj


def execute(adj, starts, rels):
    cur = set(starts)
    for r in rels:
        nxt = set()
        for c in cur:
            nxt |= adj[c].get(r, set())
        cur = nxt
        if not cur:
            break
    return cur


def gold_programs(adj, starts, answers, max_hops):
    """All shortest relation sequences from any start to any answer (BFS over relation sequences)."""
    answers = set(answers)
    frontier = {(): set(starts)}
    for h in range(1, max_hops + 1):
        nxt = collections.defaultdict(set)
        for rels, ents in frontier.items():
            for e in ents:
                for r, ts in adj[e].items():
                    nxt[rels + (r,)] |= ts
        hits = [rels for rels, ents in nxt.items() if ents & answers]
        if hits:
            return hits
        # keep frontier bounded
        frontier = dict(sorted(nxt.items(), key=lambda kv: len(kv[1]))[:5000])
    return []


class RelScorer:
    """log p(r | question, hop frontier) = log-softmax over candidate relations of cos/temperature."""

    def __init__(self, encode, temperature=0.05):
        self.encode, self.T, self.cache = encode, temperature, {}

    def rel_vecs(self, rels):
        miss = [r for r in rels if r not in self.cache]
        if miss:
            for r, v in zip(miss, self.encode([rel_text(r) for r in miss])):
                self.cache[r] = v
        return np.stack([self.cache[r] for r in rels])

    def hop_logp(self, qv, rels):
        sims = self.rel_vecs(rels) @ qv / self.T
        sims = sims - sims.max()
        return dict(zip(rels, sims - np.log(np.exp(sims).sum())))


def beam_paths(adj, starts, qv, scorer, max_hops, beam=8):
    """Returns list of (cost, rels, terminal_set) for all beam paths of length 1..max_hops,
    and the unconstrained best cost per hop count (best relation at each hop among those seen)."""
    out = []
    states = [((), set(starts), 0.0)]
    for _ in range(max_hops):
        cand = {}
        for rels, ents, c in states:
            nxt = collections.defaultdict(set)
            for e in ents:
                for r, ts in adj[e].items():
                    nxt[r] |= ts
            if not nxt:
                continue
            lp = scorer.hop_logp(qv, list(nxt))
            for r, ts in nxt.items():
                cand[rels + (r,)] = (c - lp[r], ts)
        if not cand:
            break
        top = sorted(cand.items(), key=lambda kv: kv[1][0])[:beam]
        states = [(rels, ts, c) for rels, (c, ts) in top]
        out += [(c, rels, ts) for rels, ts, c in states]
    return out


BIG = 1e3


def retract_answer_edges(graph, adj0, starts, progs, answers):
    """Targeted drift: remove the last-hop edges of every gold program that lead to a gold answer,
    as when the fact a question relies on is retracted. Other routes to the answer may survive."""
    drop = set()
    for p in progs:
        front = execute(adj0, starts, p[:-1]) if len(p) > 1 else set(starts)
        r = p[-1]
        for h in front:
            for t in adj0[h].get(r, set()) & answers:
                drop.add((t, r[len(REV):], h) if r.startswith(REV) else (h, r, t))
    return [tuple(e) for e in graph if tuple(e) not in drop]


def q_stats(paths, gold, ref_best, adj=None, starts=None, ref_prog=None):
    """gap: abstention score. With ref_prog (the calibration-time top relation path) and the current
    graph, gap = 0 if that path still executes, else BIG + (best executable cost - calibration-time
    best cost); without it, the plain cost difference. gcost: cheapest path reaching a gold answer
    (inf if none); best: cheapest executable path."""
    best = min((c for c, _, ts in paths if ts), default=np.inf)
    g = min((c for c, _, ts in paths if ts & gold), default=np.inf) if gold else np.inf
    diff = best - ref_best
    if ref_prog is not None and adj is not None:
        gap = 0.0 if execute(adj, starts, ref_prog) else BIG + (diff if np.isfinite(diff) else BIG)
    else:
        gap = diff
    return gap, g, best


def drift_graph(graph, kind, rate, rng):
    g = [tuple(x) for x in graph]
    if kind == "none" or rate == 0 or not g:
        return g
    k = max(1, int(rate * len(g)))
    if kind == "delete":
        drop = set(rng.sample(range(len(g)), min(k, len(g))))
        return [e for i, e in enumerate(g) if i not in drop]
    tails = collections.defaultdict(list)
    for h, r, t in g:
        tails[r].append(t)
    if kind == "replace":
        g2 = list(g)
        for i in rng.sample(range(len(g)), min(k, len(g))):
            h, r, t = g2[i]
            c = [x for x in set(tails[r]) if x != t]
            if c:
                g2[i] = (h, r, rng.choice(c))
        return list(dict.fromkeys(g2))
    if kind == "add":
        s = set(g)
        new = []
        for _ in range(5 * k):
            if len(new) >= k:
                break
            h, r, t = g[rng.randrange(len(g))]
            e = (h, r, rng.choice(tails[r]))
            if e not in s:
                s.add(e)
                new.append(e)
        return g + new
    raise ValueError(kind)


# ---------------- calibration rules ----------------

def cp_quantile(scores, alpha):
    s = np.sort(np.asarray(scores, float))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return s[k - 1] if k <= len(s) else np.inf


def calibrate_joint(cal_A, cal_U_gap, alpha, beta, delta=0.1, n_t=40, marginal=True):
    """Fixed-sequence test (small -> large t) certifies the false-answer risk <= beta at level delta.
    marginal=True: risk = share of ALL questions that are unanswerable and get an answer (n = all
    calibration questions); marginal=False: share of unanswerable questions that get an answer.
    tau = split-conformal quantile with abstention counted as a miss (answerable questions)."""
    gaps = np.concatenate([cal_A[:, 0], cal_U_gap]) if len(cal_U_gap) else cal_A[:, 0]
    fin = gaps[np.isfinite(gaps)]
    grid = np.unique(np.concatenate([np.quantile(fin, np.linspace(0, 1, n_t)), [np.inf]])) if len(fin) else np.array([np.inf])
    n_fa = len(cal_A) + len(cal_U_gap) if marginal else len(cal_U_gap)
    t_star = np.inf
    if len(cal_U_gap):
        t_star = -np.inf
        for t in grid:
            if binom.cdf(int(np.sum(cal_U_gap <= t)), n_fa, beta) <= delta:
                t_star = t
            else:
                break
    s = np.where(cal_A[:, 0] <= t_star, cal_A[:, 1], np.inf)
    return cp_quantile(s, alpha), t_star


def evaluate(te_A, te_U, tau, t):
    """te_A rows: (gap, gcost, best); te_U rows: (gap, best).
    t = -inf (no abstention threshold certified) or tau = inf (no finite cost threshold meets the
    miss target) means the rule is infeasible on this calibration sample: abstain on every question."""
    if t == -np.inf or not np.isfinite(tau):
        n = len(te_A) + len(te_U)
        return (1.0 if len(te_A) else np.nan), (0.0 if len(te_U) else np.nan), (1.0 if len(te_A) else np.nan), 0.0
    miss = float(np.mean(~((te_A[:, 0] <= t) & (te_A[:, 1] <= tau)))) if len(te_A) else np.nan
    hit = (te_U[:, 0] <= t) & (te_U[:, 1] <= tau) if len(te_U) else np.array([], bool)
    fa = float(np.mean(hit)) if len(te_U) else np.nan                 # among unanswerable questions
    fa_all = float(hit.sum() / (len(te_A) + len(te_U)))               # among all questions
    abst = float(np.mean(te_A[:, 0] > t)) if len(te_A) else np.nan
    return miss, fa, abst, fa_all


def run_dataset(name, recs, encode, max_hops, beam, kinds, seeds=(0, 1, 2), dseeds=(0, 1, 2),
                alphas=((0.1, 0.1), (0.2, 0.2)), temperature=0.05, use_prog_check=True, log=print):
    """recs: list of records with precomputed 'adj0', 'prog' (gold programs), 'qv' (question vector)."""
    import pandas as pd
    scorer = RelScorer(encode, temperature)
    rows = []
    for split_seed in seeds:
        rng = random.Random(split_seed)
        idx = list(range(len(recs)))
        rng.shuffle(idx)
        n = len(idx)
        cal_idx, te_idx = idx[: n // 2], idx[n // 2:]
        # calibration-time quantities
        ref = {}
        for i in idx:
            r = recs[i]
            paths = beam_paths(r["adj0"], r["q_entity"], r["qv"], scorer, max_hops, beam)
            exe = [(c, rels) for c, rels, ts in paths if ts]
            best0, top0 = min(exe) if exe else (np.inf, None)
            gold0 = set().union(*[execute(r["adj0"], r["q_entity"], p) for p in r["prog"]])
            ref[i] = (best0, q_stats(paths, gold0, best0, r["adj0"], r["q_entity"], top0 if use_prog_check else None), top0)
        cal0_A = np.array([ref[i][1][:2] for i in cal_idx])
        for kind, rates in kinds:
            for rate in rates:
                for ds in (dseeds if kind != "none" else (0,)):
                    drng = random.Random(10_000 * split_seed + 97 * ds + int(rate * 100))
                    A = {"cal": [], "te": []}
                    U = {"cal": [], "te": []}
                    for part, ids in (("cal", cal_idx), ("te", te_idx)):
                        for i in ids:
                            r = recs[i]
                            if kind == "target":
                                g1 = r["graph"]
                                if drng.random() < rate:
                                    ans0 = set().union(*[execute(r["adj0"], r["q_entity"], p) for p in r["prog"]])
                                    g1 = retract_answer_edges(g1, r["adj0"], r["q_entity"], r["prog"], ans0)
                                adj1 = index(g1)
                            else:
                                adj1 = index(drift_graph(r["graph"], kind, rate, drng))
                            gold = set().union(*[execute(adj1, r["q_entity"], p) for p in r["prog"]])
                            paths = beam_paths(adj1, r["q_entity"], r["qv"], scorer, max_hops, beam)
                            gap, g, best = q_stats(paths, gold, ref[i][0], adj1, r["q_entity"],
                                                   ref[i][2] if use_prog_check else None)
                            (A[part].append((gap, g, best)) if gold else U[part].append((gap, best)))
                    cal_A, cal_U = np.array(A["cal"]).reshape(-1, 3), np.array(U["cal"]).reshape(-1, 2)
                    te_A, te_U = np.array(A["te"]).reshape(-1, 3), np.array(U["te"]).reshape(-1, 2)
                    for alpha, beta in alphas:
                        tau_s = cp_quantile(cal0_A[:, 1], alpha)
                        tau_r = cp_quantile(cal_A[:, 1], alpha) if len(cal_A) else np.inf
                        t_naive = np.quantile(cal0_A[np.isfinite(cal0_A[:, 0]), 0], 1 - alpha / 2)
                        tau_j, t_j = calibrate_joint(cal_A[:, :2], cal_U[:, 0] if len(cal_U) else np.array([]), alpha, beta)
                        for meth, tau, t in (("static", tau_s, np.inf), ("static+naive_abstain", tau_s, t_naive),
                                             ("replay", tau_r, np.inf), ("replay+joint", tau_j, t_j)):
                            miss, fa, abst, fa_all = evaluate(te_A, te_U, tau, t)
                            rows.append(dict(data=name, signal="prog_check" if use_prog_check else "cost_gap", split=split_seed, drift=kind, rate=rate, dseed=ds,
                                             alpha=alpha, beta=beta, method=meth, miss=miss, false_answer=fa, false_answer_all=fa_all,
                                             abstain_ans=abst, feasible=bool(np.isfinite(tau)), tau=tau, t=t,
                                             cal0_reach=float(np.isfinite(cal0_A[:, 1]).mean()),
                                             cal_reach=float(np.isfinite(cal_A[:, 1]).mean()) if len(cal_A) else np.nan,
                                             n_cal_ans=len(cal_A), n_cal_unans=len(cal_U),
                                             n_te_ans=len(te_A), n_te_unans=len(te_U)))
        log(f"{name} split {split_seed} done")
    return pd.DataFrame(rows)


def prepare(recs, encode, max_hops, log=print):
    """Adds adj0, prog (gold programs) and qv; drops questions with no gold program in their subgraph."""
    out = []
    qv = encode([r["question"] for r in recs])
    for r, v in zip(recs, qv):
        adj0 = index(r["graph"])
        starts = [e for e in r["q_entity"] if e in adj0]
        if not starts or not r["a_entity"]:
            continue
        prog = gold_programs(adj0, starts, r["a_entity"], max_hops)
        if not prog:
            continue
        out.append(dict(r, adj0=adj0, prog=prog, qv=v, q_entity=starts))
    log(f"kept {len(out)} of {len(recs)} questions with a gold program within {max_hops} hops")
    return out
