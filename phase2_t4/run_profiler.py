
import sys, time
import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams

model_tag, model_id, quant, out_grid = sys.argv[1:5]
rng = np.random.default_rng(7)

def prompts(ctx, bs):  # exact length, never repeated
    return [{"prompt_token_ids": rng.integers(1000, 30000, size=ctx).tolist()} for _ in range(bs)]

def run(batch, n_tok):
    sp = SamplingParams(max_tokens=n_tok, temperature=0.0, ignore_eos=True)
    t0 = time.perf_counter()
    outs = llm.generate(batch, sp, use_tqdm=False)
    dt = time.perf_counter() - t0
    assert all(len(o.outputs[0].token_ids) == n_tok for o in outs)
    return dt

t0 = time.perf_counter()
kw = dict(model=model_id, dtype="half", max_model_len=2048, gpu_memory_utilization=0.85,
          enforce_eager=False, enable_prefix_caching=False, max_num_batched_tokens=8192, max_num_seqs=64)
if quant != "none":
    kw["quantization"] = quant
llm = LLM(**kw)
for ctx, bs in [(64, 1), (1024, 1), (256, 8), (128, 64)]:  # warm-up, counted as load time
    run(prompts(ctx, bs), 4)
load_s = time.perf_counter() - t0

rows = []
def add(phase, ctx, bs, latency_ms, std_ms, cost_s):
    rows.append({"model_tag": model_tag, "phase": phase, "ctx_tokens": ctx, "batch_size": bs,
                 "latency_ms": round(latency_ms, 3), "std_ms": round(std_ms, 3),
                 "profile_gpu_s": round(cost_s, 3), "model_load_s": round(load_s, 3)})

for ctx in [64, 256, 512, 1024]:
    for bs in [1, 2, 4, 8]:
        t = [run(prompts(ctx, bs), 1) for _ in range(3)]
        add("prefill", ctx, bs, float(np.median(t)) * 1e3, float(np.std(t)) * 1e3, sum(t))

# Prompt processing needs at most 9 steps here, so both runs share it and the difference is 32 full-batch decode steps
SHORT, LONG = 17, 49
for ctx in [128, 512, 1024]:
    for bs in [1, 4, 16, 32, 64]:
        a, b = [], []
        for _ in range(2):
            a.append(run(prompts(ctx, bs), SHORT)); b.append(run(prompts(ctx, bs), LONG))
        d = (np.array(b) - np.array(a)) / (LONG - SHORT) * 1e3
        add("decode", ctx, bs, float(np.median(d)), float(np.std(d)), sum(a) + sum(b))

df = pd.DataFrame(rows)
assert (df["latency_ms"] > 0).all(), df[df["latency_ms"] <= 0]
df.to_csv(out_grid, index=False)
print("PROFILE_DONE", model_tag, len(df), round(df["profile_gpu_s"].sum(), 2), flush=True)
