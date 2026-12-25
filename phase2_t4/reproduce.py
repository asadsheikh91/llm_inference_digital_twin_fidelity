"""Rebuild the paper's results from the raw measurements. No GPU needed.

    pip install -r requirements.txt
    python reproduce.py

For each experiment it (1) checks every request file against the run summary and trace,
(2) reruns the frozen simulator, (3) recomputes regret, tie-averaged regret, Algorithm 1 and
the fixed-configuration baseline, and (4) compares Table V with paper_table5.csv.
Exits with an error if anything does not match."""
import hashlib, json, re, sys, types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPS = ["experiment1_overload", "experiment2_reachable"]
SHA = "52bafa27047f8ad91e6c20d72cc44a675411df4c4c39483d16c80ab89b1ffd36"
KEY = ["trace", "model_tag", "qps", "slo_tier"]
REF, FLOOR = "V3_dense_full", "A4_sparse_profile"

def run(exp):
    d, out, bad = HERE / exp, [f"\n===== {exp} ====="], []
    def check(name, ok):
        out.append(f"[{'ok' if ok else 'FAIL'}] {name}")
        if not ok: bad.append(f"{exp}: {name}")

    src = (HERE / "frozen_simulator.py").read_bytes()
    check("simulator checksum matches the frozen version", hashlib.sha256(src).hexdigest() == SHA)
    sim = types.ModuleType("sim"); exec(src.decode("utf-8"), sim.__dict__)
    proto = json.loads((d / "results/protocol_frozen.json").read_text())
    slo = sim.SLO_REGIMES = {m: {k: tuple(v) for k, v in t.items()} for m, t in proto["slo_limits_ms"].items()}
    sim.configure(pd.read_csv(d / "results/t4_profile_grid.csv"), pd.read_csv(d / "results/t4_profile_costs.csv"),
                  json.loads((d / "results/kv_capacity_tokens.json").read_text()))
    gt = pd.read_csv(d / "results/gt_summary.csv")
    traces = {t: pd.read_csv(d / f"data/trace_{t}_120.csv") for t in ("conv", "code")}

    # 1. Raw request files
    wrong = 0
    for r in gt.itertuples():
        x = None
        for tag in (getattr(r, "load", None), r.qps, int(r.qps)):
            p = d / f"results/gt_requests/{r.model_tag}_{r.cfg_id}_{r.trace}_{tag}.csv"
            if p.exists(): x = pd.read_csv(p); break
            p = p.with_name(p.stem.rsplit("_", 1)[0] + f"_qps{tag}.csv")
            if p.exists(): x = pd.read_csv(p); break
        t = traces[r.trace]
        wrong += not (x is not None and len(x) == 120 and x.ok.all()
            and (x.prompt_tokens == t.ContextTokens).all() and (x.completion_tokens == t.GeneratedTokens).all()
            and abs(x.ttft_s.quantile(.99) * 1e3 - r.p99_ttft_ms) < .01
            and abs(x.tpot_s.quantile(.99) * 1e3 - r.p99_tpot_ms) < .001
            and abs(x.e2e_s.quantile(.99) - r.p99_e2e_s) < .001)
    check(f"{len(gt)} runs: 120/120 requests, exact token counts, P99 values ({wrong} wrong)", len(gt) == 144 and wrong == 0)
    logs = list((d / "logs").glob("server_*.log"))
    on = sum("True" in re.findall(r"enable_prefix_caching['\"]?\s*[=:]\s*(True|False)", p.read_text(errors="ignore")) for p in logs)
    check(f"prefix caching never enabled in {len(logs)} server logs", bool(logs) and on == 0)

    # 2. Simulator
    pred = pd.concat([sim.predict(pd.read_csv(d / f"results/gt_summary_{t}.csv"), traces[t]) for t in ("conv", "code")], ignore_index=True)
    k = ["variant", "model_tag", "cfg_id", "trace", "qps"]
    m = pred.merge(pd.read_csv(d / "results/sim_predictions_all.csv"), on=k, suffixes=("", "_saved"))
    c = ["sim_p99_ttft_ms", "sim_p99_tpot_ms", "sim_p99_e2e_s"]
    check("simulator reproduces all saved predictions", len(m) == len(pred) == 1152 and all(np.allclose(m[i], m[i + "_saved"], rtol=1e-9) for i in c))
    reg = sim.score(pred)
    m = reg.merge(pd.read_csv(d / "results/fidelity_ablation_regret.csv"), on=["variant"] + KEY, suffixes=("", "_saved"))
    check("regret matches the saved scores", len(m) == len(reg) == 288 and np.allclose(m.regret, m.regret_saved, atol=1e-4))

    # 3. Tie-averaged regret and fixed configurations
    ties, fixed = [], []
    for (v, mt, tr, q), x in pred.groupby(["variant", "model_tag", "trace", "qps"]):
        for tier, (a, b) in slo[mt].items():
            L = lambda p: np.array([sim.deploy_loss(t, u, h, a, b) for t, u, h in zip(x[p + "_p99_ttft_ms"], x[p + "_p99_tpot_ms"], x.gpu_cost_per_hr)])
            g, s = L("gt"), L("sim"); g = g - g.min()
            ties.append((v, tr, mt, q, tier, g[np.isclose(s, s.min(), rtol=1e-9, atol=1e-9)].mean()))
            if v == REF: fixed += [(tr, cfg, z) for cfg, z in zip(x.cfg_id, g)]
    reg = reg.merge(pd.DataFrame(ties, columns=["variant"] + KEY + ["tie_avg_regret"]), on=["variant"] + KEY)
    g = reg.groupby("variant")
    table = pd.DataFrame({"grid_gpu_s": g.grid_gpu_s.mean(), "e2e_mape_pct": g.e2e_mape_pct.mean(), "spearman_rho": g.spearman_rho.mean(),
        "top1_pct": g.top1_match.mean() * 100, "zero_regret_pct": g.regret.apply(lambda s: (s < 1e-9).mean() * 100), "slo_miss_pct": g.slo_miss.mean() * 100,
        "mean_regret": g.regret.mean(), "tie_avg_regret": g.tie_avg_regret.mean(), "p90_regret": g.regret.quantile(.9)}).loc[sim.ORDER]
    out.append(table.round(3).to_string())
    r = table.tie_avg_regret / table.tie_avg_regret[REF]
    out.append("Tie-averaged regret relative to V3: " + ", ".join(f"{v} {r[v]:.1f}x" for v in sim.ORDER if v.startswith("A")))
    out.append(f"Profiling time saved by A4: {100 - 100 * table.grid_gpu_s[FLOOR] / table.grid_gpu_s[REF]:.1f}%")
    conv = reg[reg.trace == "conv"]
    tc = conv.groupby("variant").tie_avg_regret.mean()
    pick = {e: (sim.select_tier(conv, e), next(f for f in sim.LADDER if tc[f] - tc[REF] <= e)) for e in proto["epsilons"]}
    check("Algorithm 1 picks A4 on conv for every tolerance, with either regret", all(p == (FLOOR, FLOOR) for p in pick.values()))
    code = reg[reg.trace == "code"].groupby("variant").regret.mean()
    F = pd.DataFrame(fixed, columns=["trace", "cfg", "r"]).pivot_table(index="cfg", columns="trace", values="r")
    # Configurations are listed by replicas, sequence cap, token budget; the first tied one is used.
    order = [f"r{a}_s{b}_b{c}" for a in (1, 2) for b in (4, 16, 64) for c in (512, 2048)]
    F = F.loc[order]; best = F.index[np.isclose(F.conv, F.conv.min(), atol=1e-9)]
    out.append(f"Held-out code regret: A4 {code[FLOOR]:.3f}, V3 {code[REF]:.3f}")
    out += [f"  best fixed configuration on conv: {b}  conv {F.conv[b]:.3f}  code {F.code[b]:.3f}" for b in best]

    # 4. Paper
    paper = pd.read_csv(HERE / "paper_table5.csv"); paper = paper[paper.experiment == exp].set_index("variant").drop(columns="experiment")
    tol = pd.Series({c: .0011 if c in ("spearman_rho", "mean_regret", "tie_avg_regret", "p90_regret") else .051 for c in paper})
    diff = (table[paper.columns] - paper.loc[table.index]).abs()
    check("Table V in the paper matches", bool((diff <= tol).all().all()))
    table.round(4).to_csv(d / "results/reproduced_table5.csv")
    return "\n".join(out), bad

if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool: res = list(pool.map(run, EXPS))
    print("\n".join(t for t, _ in res))
    bad = [b for _, x in res for b in x]
    print("\nAll checks passed." if not bad else "\nFAILED:\n" + "\n".join(bad))
    sys.exit(bool(bad))
