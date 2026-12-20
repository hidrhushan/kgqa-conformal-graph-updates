"""Stage 2: random calibration/test splits and calibration rules on per-question statistics.
Usage: python analyze.py OUT.csv IN1.csv.gz [IN2.csv.gz ...]"""
import sys
import numpy as np
import pandas as pd
from kgcp import cp_quantile, calibrate_joint, evaluate

SIGNALS = ["cost_gap", "prog", "support", "support3"]
ALPHAS = ((0.1, 0.1), (0.2, 0.2))


def run(df, n_split=20):
    rows = []
    for (data, beam), d0 in df.groupby(["data", "beam"]):
        qids = np.array(sorted(d0.qid.unique()))
        base = d0[d0.drift == "none"].set_index("qid")
        for (kind, rate, ds), d in d0.groupby(["drift", "rate", "dseed"]):
            d = d.set_index("qid")
            for s in range(n_split):
                rng = np.random.default_rng(1000 * s + 7)
                perm = rng.permutation(qids)
                cal, te = perm[: len(perm) // 2], perm[len(perm) // 2:]
                c, t = d.loc[cal], d.loc[te]
                cA, cU, tA, tU = c[c.answerable], c[~c.answerable], t[t.answerable], t[~t.answerable]
                g0 = base.loc[cal, "g0"].values
                for alpha, beta in ALPHAS:
                    def ev(meth, tau, sig, thr):
                        teA = np.c_[tA[sig].values if sig else np.zeros(len(tA)), tA.gcost.values, tA.best.values]
                        teU = np.c_[tU[sig].values if sig else np.zeros(len(tU)), tU.best.values]
                        miss, fa, abst, fa_all = evaluate(teA.reshape(-1, 3), teU.reshape(-1, 2), tau, thr)
                        rows.append(dict(data=data, beam=beam, drift=kind, rate=rate, dseed=ds, split=s,
                                         alpha=alpha, beta=beta, method=meth, miss=miss, fa_unans=fa,
                                         fa_all=fa_all, abstain_ans=abst, tau_inf=not np.isfinite(tau),
                                         n_te_unans=len(tU), n_te_ans=len(tA)))
                    tau_s = cp_quantile(g0, alpha)
                    tau_r = cp_quantile(cA.gcost.values, alpha) if len(cA) else np.inf
                    ev("static", tau_s, None, np.inf)
                    ev("replay", tau_r, None, np.inf)
                    for sig in SIGNALS:
                        tau_j, t_j = calibrate_joint(cA[[sig, "gcost"]].values, cU[sig].values, alpha, beta)
                        ev("joint:" + sig, tau_j, sig, t_j)
                        # simple fixed rule without the risk test: abstain whenever the signal is positive
                        if sig != "cost_gap":
                            ev("flag:" + sig, tau_r, sig, 0.0)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.concat([pd.read_csv(f) for f in sys.argv[2:]])
    r = run(df)
    r.to_csv(sys.argv[1], index=False)
    r["over"] = r.fa_all > r.beta
    g = r.groupby(["data", "beam", "drift", "rate", "alpha", "method"]).agg(
        miss=("miss", "mean"), fa_u=("fa_unans", "mean"), fa_all=("fa_all", "mean"), over=("over", "mean"),
        abst=("abstain_ans", "mean"), tau_inf=("tau_inf", "mean")).round(3)
    print(g.to_string())
