# Real-GPU experiments

Code, raw measurements and results for *Fidelity Floors for Digital Twins of LLM Inference Serving*.
Three experiments with 864 vLLM 0.34.0 runs of 120 requests on two NVIDIA T4 GPUs (Kaggle).

| Folder or file | Contents |
|---|---|
| `experiment1_overload/` | 6 and 14 requests/s for every model. Only 1 of 36 scenarios can meet its latency target (stress test). |
| `experiment2_reachable/` | Loads at 50% and 100% of one GPU's estimated capacity. 32 of 36 scenarios can meet their target. Main results of the paper. |
| `experiment3_repeats/` | All Experiment 2 scenarios measured again (2 or 3 repeats) and a third trace from BurstGPT. 576 runs. [Details](experiment3_repeats/README.md) |
| `analysis/` | Statistics for the revised paper, and the comparison with the released Vidur simulator (`analysis/vidur/`). |
| `notebooks/` | The Kaggle notebooks that produced the data, without saved outputs. |
| `frozen_simulator.py` | The simulator and scoring code, identical in all experiments. |
| `run_profiler.py` | The operator profiler used in Experiments 1 and 2. Experiment 3 reuses the Experiment 2 profiles. |
| `reproduce.py` | Rebuilds the results from the raw files. |
| `paper_table5.csv` | Table V as printed in the paper, used by `reproduce.py`. |

## Reproduce the results

No GPU needed. Takes about a minute (tested with Python 3.12):

    pip install -r requirements.txt
    python reproduce.py

The script checks the 288 runs of Experiments 1 and 2 against their request files, reruns the simulator, recomputes regret,
Algorithm 1 and the fixed-configuration baseline, and compares Table V with the paper.

Experiment 3, the statistics and the scoring of Vidur (a few minutes in total):

    cd analysis
    python repeats_analysis.py ../experiment3_repeats
    python revision_analysis.py ..
    python round2_analysis.py .. ../experiment3_repeats

`repeats_analysis.py` checks all 576 runs against the traces and the locked files first. Running Vidur itself needs its
source code and takes longer; see `analysis/vidur/PLAN.md` and the header of `analysis/vidur/run_vidur.py`.

To repeat the measurements, run the notebooks in order on Kaggle with the "GPU T4 x2" accelerator and
internet access on. Measured latencies will differ somewhat between GPUs and sessions.

## Files in the folders of Experiments 1 and 2

- `data/trace_*_120.csv`: sampled request lengths and arrival gaps
- `results/gt_requests/`: one file per run, one row per request
- `results/gt_summary*.csv`: P50/P99 latency and throughput per run
- `results/t4_profile_grid.csv`, `t4_profile_costs.csv`: operator timings and profiling cost
- `results/sim_predictions_all.csv`, `fidelity_ablation_regret.csv`: predictions and regret
- `results/protocol_frozen.json`: loads, latency targets, tolerances and simulator checksum, saved before measuring
- `results/tier_choice_locked.json`: tier chosen on `conv` before any `code` result was scored
- `results/figures/`: plots made by the notebooks (the paper's figures are drawn in LaTeX)
- `logs/`: vLLM server and profiler logs, package versions

## Please note

- Experiment 2's loads and latency targets were chosen after seeing Experiment 1.
- Experiment 2 ran in two Kaggle sessions. A connection-reuse error in our load generator stopped the first
  after 130 runs. Notebook 3 ran the last 14. The failed attempt is kept as
  `logs/failed_session1_*.csv`, and `results/repeat_check.csv` compares two runs repeated in both sessions.
- Experiment 1 was not repeated. Regret near saturation changed by about a factor of two between Experiments 2 and 3.
- The simulator was developed on an earlier benchmark round, which is not included: its prompts were about half
  the intended length and prefix caching was probably active.
- Tie-averaged regret was added after the results were scored. Algorithm 1 uses the original rule.
- `results/baselines.csv` lists only one of the four fixed configurations that tie on `conv` in Experiment 2.
  The paper reports their average, and `reproduce.py` prints all four.

## Data sources

The request lengths of `chat` come from [BurstGPT](https://github.com/HPMLL/BurstGPT) (CC-BY-4.0); see `experiment3_repeats/README.md`.
Those of `conv` and `code` are sampled from the
[Azure Public Dataset](https://github.com/Azure/AzurePublicDataset) (LLM inference trace 2023, conversation and
code), licensed CC-BY-4.0. We kept requests with at least 16 input and 8 output tokens, capped lengths at
1024/128 tokens and generated new arrival times. Prompts are random tokens and contain no user text.
