"""Runs the released Vidur simulator on our T4 profiles. See PLAN.md. No GPU needed.
Usage: python run_vidur.py <vidur checkout> <phase2_t4 folder> <Experiment 3 folder> <work dir> <variant> [seed, default 42]   -> predictions_<variant>_s<seed>.csv"""
import sys, json, os, logging
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd
VID, P2, E3, WORK, VAR = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), Path(sys.argv[4]).resolve(), sys.argv[5]
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 42; TAG = f"{VAR}_s{SEED}"; WORK = WORK/TAG
OUT = Path(__file__).resolve().parent; sys.path.insert(0, str(VID)); WORK.mkdir(parents=True, exist_ok=True); os.chdir(WORK)
os.environ["WANDB_MODE"] = "disabled"
from vidur.config import *                                     # noqa
from vidur.config.model_config import Llama2ModelConfig
from vidur.config.device_sku_config import BaseDeviceSKUConfig
from vidur.config.node_sku_config import BaseNodeSKUConfig
from vidur.config import config as C
import vidur.simulator as VS
from vidur.entities import Replica, Request, Batch
from vidur.execution_time_predictor import ExecutionTimePredictorRegistry as REG
from vidur.utils.random import set_seeds
logging.disable(logging.INFO)

@dataclass
class T4(BaseDeviceSKUConfig):
    fp16_tflops: int = 65
    total_memory_gb: int = 16
    @staticmethod
    def get_type(): return "t4"
@dataclass
class T4Node(BaseNodeSKUConfig):
    num_devices_per_node: int = 2
    @staticmethod
    def get_type(): return "t4_pair"
def model(tag, layers, heads, kv, emb, mlp, vocab, bias):
    @dataclass
    class Cfg(Llama2ModelConfig):
        num_layers: int = layers; num_q_heads: int = heads; num_kv_heads: int = kv; embedding_dim: int = emb
        mlp_hidden_dim: int = mlp; vocab_size: int = vocab; use_qkv_bias: bool = bias; max_position_embeddings: int = 4096
        @staticmethod
        def get_name(): return tag
    return Cfg
MODELS = {t: model(t, *a) for t, a in {"qwen05b": (24, 14, 2, 896, 4864, 151936, True), "tinyllama1b": (22, 32, 4, 2048, 5632, 32000, False),
                                       "qwen7b_awq": (28, 28, 4, 3584, 18944, 152064, True)}.items()}

# ---------- operator tables from measured step times
def nnls(A, y, w):
    from scipy.optimize import nnls as f
    return f(A*w[:, None], y*w)[0]
def tables(tag, prof, d):
    x = prof[prof.model_tag == tag]; L = MODELS[tag]().num_layers
    p, dc = x[x.phase == "prefill"], x[x.phase == "decode"]
    if VAR == "4pt":
        p = p[p.ctx_tokens.isin([64, 1024]) & (p.batch_size == 1)]
        q = dc[((dc.ctx_tokens == 128) & (dc.batch_size == 1)) | ((dc.ctx_tokens == 1024) & (dc.batch_size == 64))].sort_values("batch_size")
        n, y = p.ctx_tokens.values.astype(float), p.latency_ms.values; b = (y[1]-y[0])/(n[1]-n[0]); a, c = y[0]-b*n[0], 0.0
        y0, y1 = q.latency_ms.values; D = lambda bs, kv: y0+(y1-y0)*(bs-1)/63
    else:
        k, n, y = p.batch_size.values.astype(float), p.ctx_tokens.values.astype(float), p.latency_ms.values
        a, b, c = nnls(np.c_[np.ones(len(p)), k*n, k*n*n/1024], y, 1/y)
        g = dc.pivot(index="batch_size", columns="ctx_tokens", values="latency_ms"); B, X = g.index.values, g.columns.values
        def D(bs, kv):
            r = np.array([np.interp(bs, B, g[i].values) for i in X])
            return r[2]+(r[2]-r[1])*(kv-1024)/512 if kv > 1024 else np.interp(kv, X, r)
    a0 = a if VAR == "31pt_dispatch" else 0.0
    tok = lambda N: b*N
    raw = VAR == "31pt_raw"
    Ns = sorted({int(i) for i in (p.batch_size*p.ctx_tokens)} | {1}) if raw else list(range(1, 9))+list(range(16, 4097, 8))
    ops = ["attn_pre_proj", "attn_post_proj", "mlp_up_proj", "mlp_down_proj", "mlp_act", "input_layernorm", "post_attention_layernorm", "attn_rope", "add"]
    m = MODELS[tag](); base = dict(n_head=m.num_q_heads, n_kv_head=m.num_kv_heads, n_embd=m.embedding_dim, n_expanded_embd=m.mlp_hidden_dim, vocab_size=m.vocab_size, use_gated_mlp=True, num_tensor_parallel_workers=1)
    pd.DataFrame([{**{f"time_stats.{o}.median": 0.0 for o in ops}, "time_stats.mlp_up_proj.median": tok(N)/L, "num_tokens": N, **base} for N in Ns]).to_csv(d/f"{tag}_mlp.csv", index=False)
    rows = []; at = dict(n_embd=m.embedding_dim, n_q_head=m.num_q_heads, n_kv_head=m.num_kv_heads, block_size=16, num_tensor_parallel_workers=1)
    chunks = [64, 256, 512, 1024] if raw else [1, 8, 16, 32, 48]+list(range(64, 2049, 32)); kvs = [0] if raw else range(0, 2049, 64)
    for kv in kvs:
        for n in chunks: rows.append({"time_stats.attn_prefill.median": (a0+c*(n*n+2*n*kv)/1024)/L, "batch_size": 1, "prefill_chunk_size": n, "kv_cache_size": kv, **at})
    grid = [(i, j) for i in dc.batch_size.unique() for j in dc.ctx_tokens.unique()] if raw else [(i, j) for i in range(1, 65) for j in range(0, 2049, 64)]
    for bs, kv in grid: rows.append({"time_stats.attn_decode.median": max(0.0, float(D(bs, kv))-tok((bs+7)//8*8))/L, "batch_size": bs, "prefill_chunk_size": 0, "kv_cache_size": kv, **at})
    pd.DataFrame(rows).to_csv(d/f"{tag}_attention.csv", index=False)
    return dict(a=a, b=b, c=c)

# ---------- run
orig, memo = REG.get, {}
def cached(t, **kw):                       # same predictor object reused between runs; trained once per table
    k = (kw["predictor_config"].compute_input_file,)
    if k not in memo: memo[k] = orig(t, **kw)
    return memo[k]
REG.get = cached
VS.Simulator._write_output = lambda self: None
def simulate(tag, tr, qps, r, s, b, kv, d):
    f = WORK/f"trace_{VAR}.csv"; pd.DataFrame(dict(arrived_at=np.cumsum(tr.unit_gap.to_numpy())/qps, num_prefill_tokens=tr.ContextTokens, num_decode_tokens=tr.GeneratedTokens)).to_csv(f, index=False)
    kw = dict(compute_input_file=str(d/f"{tag}_mlp.csv"), attention_input_file=str(d/f"{tag}_attention.csv"), prediction_max_prefill_chunk_size=2048, prediction_max_batch_size=64,
              attention_decode_batching_overhead_fraction=0.0, attention_prefill_batching_overhead_fraction=0.0)
    if VAR == "31pt_linear": pc = C.LinearRegressionExecutionTimePredictorConfig(**kw)
    elif VAR == "31pt_raw": pc = C.RandomForrestExecutionTimePredictorConfig(**kw)
    else: pc = C.RandomForrestExecutionTimePredictorConfig(num_estimators=[250], max_depth=[32], min_samples_split=[2], **kw)   # interpolated tables carry no noise
    off = dict(write_metrics=False, enable_chrome_trace=False, store_plots=False, store_request_metrics=False, store_batch_metrics=False, store_utilization_metrics=False, output_dir=str(WORK/f"o_{VAR}"), cache_dir=str(d/"cache"))
    cfg = C.SimulationConfig(log_level="error", seed=SEED, cluster_config=C.ClusterConfig(num_replicas=r, replica_config=C.ReplicaConfig(model_name=tag, device="t4", network_device="t4_pair", memory_margin_fraction=0.0),
            replica_scheduler_config=C.SarathiSchedulerConfig(batch_size_cap=s, chunk_size=b, num_blocks=kv//16)), request_generator_config=C.TraceRequestGeneratorConfig(trace_file=str(f)), execution_time_predictor_config=pc, metrics_config=C.MetricsConfig(**off))
    for k in (Replica, Request, Batch): k._id = -1     # Vidur numbers these per process; start every run from 0
    sim = VS.Simulator(cfg); q = [e[1]._request for e in sim._event_queue]; g = {id(i): i.num_decode_tokens for i in q}; sim.run()
    assert len(q) == 120 and all(i.completed for i in q)
    tt = np.array([i.prefill_completed_at-i.arrived_at for i in q]); e = np.array([i.completed_at-i.arrived_at for i in q]); tp = np.array([(i.completed_at-i.prefill_completed_at)/max(1, g[id(i)]-1) for i in q])
    return np.quantile(tt, .99)*1e3, np.quantile(tp, .99)*1e3, np.quantile(e, .99), sum(i.num_restarts for i in q)

if __name__ == "__main__":
    set_seeds(SEED)                        # as in Vidur's own main.py, whose default seed is 42
    kvcap = json.loads((P2/"experiment2_reachable/results/kv_capacity_tokens.json").read_text()); rows, fits = [], {}
    for exp, folder in (("exp2", P2/"experiment2_reachable"), ("exp1", P2/"experiment1_overload")):
        prof = pd.concat([pd.read_csv(folder/f"results/profile_grid_{t}.csv") for t in MODELS]); d = WORK/f"tab_{VAR}_{exp}"; d.mkdir(exist_ok=True)
        for t in MODELS: fits[f"{exp} {t}"] = tables(t, prof, d)
        gt = pd.read_csv(folder/"results/gt_summary.csv"); jobs = [(t, tr, q) for t, tr, q in gt[["model_tag", "trace", "qps"]].drop_duplicates().itertuples(index=False)]
        traces = {k: pd.read_csv(folder/f"data/trace_{k}_120.csv") for k in ("conv", "code")}
        if exp == "exp2":
            traces["chat"] = pd.read_csv(E3/"7b/data/trace_chat_120.csv")
            g = pd.concat([pd.read_csv(E3/p/"results/gt_runs.csv") for p in ("7b", "small")]); jobs += list(g[g.trace == "chat"][["model_tag", "trace", "qps"]].drop_duplicates().itertuples(index=False, name=None))
        for t, tr, q in jobs:
            for r in (1, 2):
                for s in (4, 16, 64):
                    for b in (512, 2048):
                        v = simulate(t, traces[tr], q, r, s, b, kvcap[t], d)
                        rows.append(dict(variant="Vidur_"+VAR, seed=SEED, exp=exp, model_tag=t, trace=tr, qps=q, cfg_id=f"r{r}_s{s}_b{b}", gpu_cost_per_hr=.35*r, sim_p99_ttft_ms=v[0], sim_p99_tpot_ms=v[1], sim_p99_e2e_s=v[2], restarts=v[3]))
    pd.DataFrame(rows).to_csv(OUT/f"predictions_{TAG}.csv", index=False); (WORK/f"fits_{VAR}.json").write_text(json.dumps(fits, indent=1)); print(VAR, len(rows), "runs, restarts", sum(r["restarts"] for r in rows))
