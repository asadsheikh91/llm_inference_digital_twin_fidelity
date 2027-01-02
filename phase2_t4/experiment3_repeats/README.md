# Experiment 3: repeated runs and a third trace

576 vLLM 0.34.0 runs of 120 requests on two NVIDIA T4 GPUs (Kaggle), in two sessions:

| Folder | Models | Repeats | Runs |
|---|---|---|---|
| `7b/` | `qwen7b_awq` | 2 | 144 |
| `small/` | `qwen05b`, `tinyllama1b` | 3 | 432 |

Each repeat covers every Experiment 2 scenario (`conv`, `code`) and the new `chat` trace.

## Files in each folder

- `data/`: inputs taken unchanged from Experiment 2 (profiling grid, KV capacity, latency limits, chosen tier, simulator) and the three traces
- `results/protocol_frozen.json`: **configuration lock**, written before the first run: UTC time, loads, latency limits, seeds, and checksums of the simulator, the `chat` trace and the recommendations
- `results/recommendations_locked.csv`, `sim_predictions_locked.csv`: every variant's recommendations and predictions, saved before the first run
- `results/gt_runs.csv`: one row per run
- `results/gt_requests/`: one file per run, one row per request
- `results/*_by_repeat.csv`, `repeat_spread.csv`: summaries made by the notebook
- `logs/`: vLLM server logs, and `environment.txt` with the GPUs and all package versions. GPU clocks, temperatures and the driver version were not logged.

## The `chat` sample (BurstGPT)

`data/trace_chat_120.csv`, identical in both folders. It contains lengths only, no text.

| | |
|---|---|
| Source | [BurstGPT](https://github.com/HPMLL/BurstGPT) (Wang et al., KDD 2025), `data/BurstGPT_1.csv`, commit `d895a53bb7b8ec137d0d2fe203b335835a78c10a` |
| SHA-256 of the source file | `46fc9480ef0b748ecb2b51d512ff08c196b031782cbe6f78e28044d768e86d5a` |
| SHA-256 of our sample | `3ed3324c75e79af1a4edd860e67af7b6428d4a2de923dd834a9359ff228efa76` |
| Selection | Log type "Conversation log", at least 16 request and 8 response tokens, 120 rows drawn with seed 2028 |
| Changes | Lengths capped at 1024 input and 128 output tokens; original arrival times replaced by Poisson gaps (`unit_gap`) |
| `source_row` | Row in the source file, counted from 0 without the header |
| Load | Set from the mean lengths of 1,000 other rows (`chat_pilot_mean_tokens`), not from the sample |
| Licence | CC-BY-4.0, as the source |
