# Vidur on our T4 profiles: plan fixed before any Vidur result was scored

All serving measurements were already known when this was written (2 January 2027). The plan therefore fixes the mapping, the
variants and the metrics in advance; it does not make the comparison blind.

* Code: microsoft/vidur, commit abae7f63aa857300f5cdc6f5e0d27860cd24721b, source files unmodified. The T4 and the three models are
  registered from outside through Vidur's own configuration classes.
* Scheduler: Vidur's Sarathi-Serve scheduler (chunked prefill, decodes first), as in vLLM with chunked prefill. chunk_size = b,
  batch_size_cap = s, round-robin routing over r replicas, 16-token blocks, num_blocks = KV capacity reported by vLLM / 16,
  default watermark (1%).
* Requests: same lengths and arrival times as the client replayed.
* Operator tables: Vidur's own profiler supports neither the T4 stack nor 4-bit AWQ Marlin kernels, so the tables are derived from
  our measured step times (the grids V3 and A4 use). Vidur adds, per layer, operators that depend on the number of tokens in the
  batch, a prefill-attention term in chunk size squared, and a decode-attention term in batch size and context.
    - prefill: latency = a + b*N + c*sum(n^2)/1024 by least squares on relative error, b, c >= 0. The offline dispatch time a is left
      out, as in our simulator. b goes to the token operators, c to prefill attention; a chunk n behind k cached tokens costs
      c*(n^2 + 2nk)/1024.
    - decode: measured step time, interpolated linearly in batch size and context (held at 128 tokens below, extended linearly above
      1024), minus the token-operator share, goes to decode attention.
    - step times already contain CPU time and batching effects, so Vidur's separate CPU-overhead model stays off (its default) and
      its two batching-overhead fractions are 0.
* Variants
    - Vidur-31 (main): all 31 points, Vidur's default random-forest predictor.
    - Vidur-4 (main): the 4 points of A4; prefill through 2 points (linear), decode linear in batch size.
    - sensitivity, same 31 points: linear-regression predictor; dispatch time a kept in every prefill; tables holding only the
      profiled points, with no interpolation.
* Scoring: same loss, SLO limits, tie rule, regret, MAPE and bootstrap as for our variants, on Experiment 2, Experiment 3 (repeats
  averaged) and Experiment 1. Vidur-31 and Vidur-4 are compared with each other and with V3.
* No setting is changed after scoring. Every variant run is reported.

## Added after the first scoring (2 January 2027)
The first run did not set a random seed, although Vidur's own main.py does (default 42), so its random forests could not be reproduced.
The runner now calls Vidur's set_seeds. Seed 42 is the reported run, and seeds 1 to 4 show how much the forests matter. Nothing else
changed. The unseeded predictions are kept in first_unseeded/.
