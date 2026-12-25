"""Frozen simulator and scoring code. Logic is the final cell (cell 9) of the original notebook.
Only edits: arrivals come from the trace file, and inputs are set by configure()."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

prof_df = cost_df = KV_CAP_TOKENS = None

def configure(prof, cost, kv_cap):
    global prof_df, cost_df, KV_CAP_TOKENS
    prof_df, cost_df, KV_CAP_TOKENS = prof, cost.set_index("model_tag"), kv_cap

ANALYTICAL_SPECS = {
    "qwen05b":     {"params_b": 0.49, "bytes_per_param": 2.0},
    "tinyllama1b": {"params_b": 1.10, "bytes_per_param": 2.0},
    "qwen7b_awq":  {"params_b": 7.60, "bytes_per_param": 0.55},
}
SLO_REGIMES = {
    "qwen05b":     {"tight": (100.0,  8.5), "medium": (350.0, 10.0), "loose": (1000.0, 12.0)},
    "tinyllama1b": {"tight": (150.0, 15.0), "medium": (500.0, 18.0), "loose": (2500.0, 25.0)},
    "qwen7b_awq":  {"tight": (350.0, 40.0), "medium": (1200.0, 55.0), "loose": (8000.0, 85.0)},
}

def fit_profile_model(model_tag, density="dense", batch_contention=True):
    sub = prof_df[prof_df["model_tag"] == model_tag].copy()
    if density == "zero":
        spec = ANALYTICAL_SPECS[model_tag]
        p_b, bpp = spec["params_b"], spec["bytes_per_param"]
        pf_ms_tok = (2.0 * p_b * 1e9) / (65e12 * 0.25) * 1000.0
        dc_base = (p_b * 1e9 * bpp) / (320e9 * 0.50) * 1000.0
        return {
            "pf_slope": pf_ms_tok,
            "decode_fn": lambda bs, avg_ctx: max(1.0, dc_base),
            "grid_gpu_s": 0.0,
            "total_gpu_s": 0.0,
        }

    if density == "sparse":
        pf = sub[(sub["phase"] == "prefill") & (sub["ctx_tokens"].isin([64, 1024])) & (sub["batch_size"] == 1)]
        dc = sub[(sub["phase"] == "decode") & (sub["ctx_tokens"].isin([128, 1024])) & (sub["batch_size"].isin([1, 64]))].iloc[[0, -1]]
    elif density == "medium":
        pf = sub[(sub["phase"] == "prefill") & (sub["ctx_tokens"].isin([64, 512, 1024])) & (sub["batch_size"].isin([1, 4]))]
        dc = sub[(sub["phase"] == "decode") & (sub["ctx_tokens"].isin([128, 1024])) & (sub["batch_size"].isin([1, 16, 64]))]
    else:
        pf = sub[sub["phase"] == "prefill"]
        dc = sub[sub["phase"] == "decode"]

    grid_s = float(pf["profile_gpu_s"].sum() + dc["profile_gpu_s"].sum())
    total_s = float(cost_df.loc[model_tag, "load_s"]) + grid_s

    # Incremental prefill slope (ms/token) — removes fixed offline llm.generate() dispatch intercept
    pf_x = (pf["ctx_tokens"] * pf["batch_size"]).values.astype(float)
    pf_y = pf["latency_ms"].values.astype(float)
    A_pf = np.vstack([np.ones_like(pf_x), pf_x]).T
    coef_pf, _, _, _ = np.linalg.lstsq(A_pf, pf_y, rcond=None)
    pf_slope = max(1e-4, float(coef_pf[1]))

    dc_bs = dc["batch_size"].values.astype(float)
    dc_ctx = dc["ctx_tokens"].values.astype(float)
    dc_y = dc["latency_ms"].values.astype(float)
    base_bs1 = float(dc[dc["batch_size"] == 1]["latency_ms"].mean()) if (dc["batch_size"] == 1).any() else float(dc_y.min())

    if batch_contention and len(dc) >= 3:
        A_dc = np.vstack([np.ones_like(dc_bs), dc_bs, dc_bs * dc_ctx / 1024.0]).T
        coef_dc, _, _, _ = np.linalg.lstsq(A_dc, dc_y, rcond=None)
        dc_a, dc_b, dc_c = max(1.0, float(coef_dc[0])), max(0.0, float(coef_dc[1])), max(0.0, float(coef_dc[2]))
    elif batch_contention and len(dc) == 2:
        slope = max(0.0, (dc_y[-1] - dc_y[0]) / max(1.0, dc_bs[-1] - dc_bs[0]))
        dc_a, dc_b, dc_c = max(1.0, dc_y[0] - slope * dc_bs[0]), slope, 0.0
    else:
        dc_a, dc_b, dc_c = max(1.0, base_bs1), 0.0, 0.0

    return {
        "pf_slope": pf_slope,
        "decode_fn": lambda bs, avg_ctx: dc_a + dc_b * bs + dc_c * (bs * avg_ctx / 1024.0),
        "grid_gpu_s": round(grid_s, 2),
        "total_gpu_s": round(total_s, 2),
    }

def simulate_config(model_tag, trace_df, qps, replicas, max_seqs, max_batched,
                    density="dense", sep_phase=True, batch_contention=True, queue_sim=True):
    pm = fit_profile_model(model_tag, density=density, batch_contention=batch_contention)
    arrivals = np.cumsum(trace_df["unit_gap"].to_numpy()) / qps  # same arrivals the client replays
    kv_cap = KV_CAP_TOKENS[model_tag]

    if not queue_sim:
        ttfts, tpots, e2es = [], [], []
        avg_ctx = float(trace_df["ContextTokens"].mean())
        eff_qps = qps / replicas
        for _, row in trace_df.iterrows():
            ctx, gen = int(row.ContextTokens), int(row.GeneratedTokens)
            tpot_s = pm["decode_fn"](min(max_seqs, max(1.0, eff_qps * 0.5)), avg_ctx) / 1000.0
            pf_s = (pm["pf_slope"] * ctx / 1000.0) if sep_phase else (tpot_s * 2.0)
            ttfts.append(pf_s * 1000.0); tpots.append(tpot_s * 1000.0); e2es.append(pf_s + tpot_s * gen)
        return {
            "sim_p99_ttft_ms": float(np.quantile(ttfts, 0.99)),
            "sim_p99_tpot_ms": float(np.quantile(tpots, 0.99)),
            "sim_p99_e2e_s": float(np.quantile(e2es, 0.99)),
            "grid_gpu_s": pm["grid_gpu_s"], "total_gpu_s": pm["total_gpu_s"],
        }

    all_ttft, all_tpot, all_e2e = [], [], []
    for r in range(replicas):
        reqs = [
            {"arr": float(arrivals[i]), "ctx": int(row.ContextTokens), "gen": int(row.GeneratedTokens),
             "pf_rem": int(row.ContextTokens), "gen_done": 0, "first_tok": None}
            for i, row in trace_df.iterrows() if i % replicas == r
        ]
        idx, n, waiting, running, t = 0, len(reqs), [], [], 0.0
        while idx < n or waiting or running:
            while idx < n and reqs[idx]["arr"] <= t:
                waiting.append(reqs[idx]); idx += 1
            if not running and not waiting:
                t = reqs[idx]["arr"]; continue

            kv_used = sum(q["ctx"] + q["gen_done"] for q in running)
            while waiting and len(running) < max_seqs:
                nxt = waiting[0]
                if kv_used + nxt["ctx"] + nxt["gen"] <= kv_cap or not running:
                    running.append(waiting.pop(0)); kv_used += nxt["ctx"] + nxt["gen"]
                else:
                    break

            budget = max_batched
            decode_reqs = [q for q in running if q["pf_rem"] == 0]
            prefill_reqs = [q for q in running if q["pf_rem"] > 0]
            n_dec = min(len(decode_reqs), budget)
            budget -= n_dec

            pf_tokens_step, pf_advanced = 0, []
            for q in prefill_reqs:
                if budget <= 0:
                    break
                take = min(q["pf_rem"], budget)
                pf_tokens_step += take; budget -= take; pf_advanced.append((q, take))

            avg_ctx_run = sum(q["ctx"] + q["gen_done"] for q in running) / max(1, len(running))
            base_step_ms = pm["decode_fn"](max(1, n_dec), avg_ctx_run) if n_dec > 0 else pm["decode_fn"](1, avg_ctx_run) * 0.5
            if sep_phase:
                step_ms = base_step_ms + pm["pf_slope"] * pf_tokens_step
            else:
                # Lumped phase ablation: ignores prefill compute scaling
                step_ms = pm["decode_fn"](max(1, n_dec + len(pf_advanced)), avg_ctx_run)

            t += step_ms / 1000.0
            for q, take in pf_advanced:
                q["pf_rem"] -= take
                if q["pf_rem"] == 0:
                    q["gen_done"] = 1; q["first_tok"] = t
            for q in decode_reqs[:n_dec]:
                q["gen_done"] += 1

            still = []
            for q in running:
                if q["pf_rem"] == 0 and q["gen_done"] >= q["gen"]:
                    ft = q["first_tok"] if q["first_tok"] is not None else t
                    all_ttft.append((ft - q["arr"]) * 1000.0)
                    all_tpot.append((t - ft) / max(1, q["gen"] - 1) * 1000.0)
                    all_e2e.append(t - q["arr"])
                else:
                    still.append(q)
            running = still

    return {
        "sim_p99_ttft_ms": float(np.quantile(all_ttft, 0.99)),
        "sim_p99_tpot_ms": float(np.quantile(all_tpot, 0.99)),
        "sim_p99_e2e_s": float(np.quantile(all_e2e, 0.99)),
        "grid_gpu_s": pm["grid_gpu_s"], "total_gpu_s": pm["total_gpu_s"],
    }

VARIANTS = {
    "V0_analytical":      dict(density="zero",   sep_phase=False, batch_contention=False, queue_sim=False),
    "V1_sparse_coarse":   dict(density="sparse", sep_phase=True,  batch_contention=False, queue_sim=False),
    "V2_medium_cb":       dict(density="medium", sep_phase=True,  batch_contention=True,  queue_sim=True),
    "V3_dense_full":      dict(density="dense",  sep_phase=True,  batch_contention=True,  queue_sim=True),
    "A1_no_phase_sep":    dict(density="dense",  sep_phase=False, batch_contention=True,  queue_sim=True),
    "A2_no_batch_cont":   dict(density="dense",  sep_phase=True,  batch_contention=False, queue_sim=True),
    "A3_no_queue_sim":    dict(density="dense",  sep_phase=True,  batch_contention=True,  queue_sim=False),
    "A4_sparse_profile":  dict(density="sparse", sep_phase=True,  batch_contention=True,  queue_sim=True),
}

def deploy_loss(ttft, tpot, cost_hr, slo_ttft, slo_tpot, lam=10.0):
    return (cost_hr / 0.70) + lam * (max(0.0, (ttft - slo_ttft) / slo_ttft) + max(0.0, (tpot - slo_tpot) / slo_tpot))

def predict(gt_df, trace_df):
    """Run all variants for the ground-truth rows of ONE trace."""
    rows = []
    for v_name, kwargs in VARIANTS.items():
        for _, r in gt_df.iterrows():
            out = simulate_config(
                r["model_tag"], trace_df, float(r["qps"]),
                int(r["replicas"]), int(r["max_num_seqs"]), int(r["max_num_batched_tokens"]), **kwargs
            )
            rows.append({
                "variant": v_name, "model_tag": r["model_tag"], "cfg_id": r["cfg_id"],
                "trace": r["trace"], "qps": float(r["qps"]), "gpu_cost_per_hr": float(r["gpu_cost_per_hr"]),
                "gt_p99_ttft_ms": float(r["p99_ttft_ms"]), "gt_p99_tpot_ms": float(r["p99_tpot_ms"]),
                "gt_p99_e2e_s": float(r["p99_e2e_s"]), **out,
            })
    df = pd.DataFrame(rows)
    df["e2e_ape"] = np.abs(df["sim_p99_e2e_s"] - df["gt_p99_e2e_s"]) / np.maximum(0.01, df["gt_p99_e2e_s"])
    return df

def score(sim_df):
    """Serving-decision regret for every scenario in sim_df."""
    regret_rows = []
    for (v_name, m_tag, trace, qps), grp in sim_df.groupby(["variant", "model_tag", "trace", "qps"]):
        for slo_name, (s_ttft, s_tpot) in SLO_REGIMES[m_tag].items():
            gt_l = [deploy_loss(r.gt_p99_ttft_ms, r.gt_p99_tpot_ms, r.gpu_cost_per_hr, s_ttft, s_tpot) for r in grp.itertuples()]
            sm_l = [deploy_loss(r.sim_p99_ttft_ms, r.sim_p99_tpot_ms, r.gpu_cost_per_hr, s_ttft, s_tpot) for r in grp.itertuples()]
            oi, ci = int(np.argmin(gt_l)), int(np.argmin(sm_l))
            or_, cr_ = grp.iloc[oi], grp.iloc[ci]
            o_ok = (or_["gt_p99_ttft_ms"] <= s_ttft) and (or_["gt_p99_tpot_ms"] <= s_tpot)
            c_ok = (cr_["gt_p99_ttft_ms"] <= s_ttft) and (cr_["gt_p99_tpot_ms"] <= s_tpot)
            rho = float(spearmanr(gt_l, sm_l).statistic)
            regret_rows.append({
                "variant": v_name, "model_tag": m_tag, "trace": trace, "qps": qps, "slo_tier": slo_name,
                "top1_match": int(or_["cfg_id"] == cr_["cfg_id"]),
                "regret": round(gt_l[ci] - gt_l[oi], 4),
                "slo_miss": int(o_ok and not c_ok),
                "delta_cost_hr": round(float(cr_["gpu_cost_per_hr"] - or_["gpu_cost_per_hr"]), 3),
                "spearman_rho": 0.0 if np.isnan(rho) else round(rho, 4),
                "grid_gpu_s": float(grp["grid_gpu_s"].iloc[0]),
                "total_gpu_s": float(grp["total_gpu_s"].iloc[0]),
                "e2e_mape_pct": round(float(grp["e2e_ape"].mean()) * 100.0, 2),
            })

    return pd.DataFrame(regret_rows)

ORDER = ["V0_analytical", "V1_sparse_coarse", "V2_medium_cb", "V3_dense_full",
         "A1_no_phase_sep", "A2_no_batch_cont", "A3_no_queue_sim", "A4_sparse_profile"]

def summarise(reg_df):
    return reg_df.groupby("variant").agg(
        grid_gpu_s=("grid_gpu_s", "mean"),
        e2e_mape_pct=("e2e_mape_pct", "mean"),
        spearman_rho=("spearman_rho", "mean"),
        top1_acc_pct=("top1_match", lambda s: s.mean() * 100.0),
        slo_miss_pct=("slo_miss", lambda s: s.mean() * 100.0),
        mean_regret=("regret", "mean"),
        p90_regret=("regret", lambda s: np.quantile(s, 0.90)),
    ).loc[ORDER].round(3)

LADDER = ["V0_analytical", "V1_sparse_coarse", "A4_sparse_profile", "V2_medium_cb", "V3_dense_full"]

def select_tier(conv_reg_df, eps):
    """Paper Algorithm 1: cheapest tier with regret(f) - regret(V3) <= eps, else V3.
    LADDER is already in cost order, with ties broken static before queue-aware."""
    m = conv_reg_df.groupby("variant")["regret"].mean()
    for f in LADDER:
        if m[f] - m["V3_dense_full"] <= eps:
            return f
    return "V3_dense_full"
