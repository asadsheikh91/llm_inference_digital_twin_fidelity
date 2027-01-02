"""Does Vidur, with our operator tables, return the step times we measured? Same arguments as run_vidur.py (Experiment 2 tables; writes nothing)."""
import run_vidur as RV
from run_vidur import *
set_seeds(SEED); P = pd.concat([pd.read_csv(P2/f"experiment2_reachable/results/profile_grid_{t}.csv") for t in MODELS]); d = WORK/f"tab_{VAR}_exp2"; d.mkdir(exist_ok=True); out = []
for t in MODELS:
    f = tables(t, P, d); tr = pd.DataFrame(dict(unit_gap=[1.]*120, ContextTokens=64, GeneratedTokens=8)); simulate(t, tr, .1, 1, 64, 2048, 10**6, d)     # builds the predictor through the normal path
    pred = [v for k, v in memo.items() if f"{t}_mlp" in k[0]][0]
    def step(reqs, n): return pred.get_execution_time(Batch(0, reqs, n), 0).total_time*1e3
    for x in P[P.model_tag == t].itertuples():
        k, n, y = x.batch_size, x.ctx_tokens, x.latency_ms
        if x.phase == "prefill":
            if k*n > 2048: continue                                                        # larger than any chunk used here
            v = step([Request(0, n, 8) for _ in range(k)], [n]*k); ref = y-f["a"]*(VAR != "31pt_dispatch")
        else:
            R = [Request(0, max(n-1, 1), 1000, n) for _ in range(k)]
            for r in R: r._is_prefill_complete = True
            v = step(R, [1]*k); ref = y
        out.append(dict(model=t, phase=x.phase, err=100*(v/ref-1)))
o = pd.DataFrame(out); print(VAR, "signed error % of Vidur's step time against the measured one (prefill: without the dispatch time)"); print(o.groupby(["model", "phase"]).err.describe()[["count", "mean", "min", "max"]].round(1).to_string()); print("mean absolute", o.assign(e=o.err.abs()).groupby("phase").e.mean().round(1).to_dict())
