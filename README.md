# Fidelity Floors for Digital Twins of LLM Inference Serving

**Research question:** How detailed does a simulator ("digital twin") of an LLM serving system need to be before its deployment decisions (number of GPUs, batch limits) are as good as decisions made from real measurements, and how much GPU profiling time does that take?

Authors: Asad Amad, Ahyan Ali Khan, Muhammad Islam, Basharat Hussain

## Repository structure

| Path | Contents |
|---|---|
| [`phase2_t4/`](phase2_t4/README.md) | The three real-GPU experiments reported in the paper (864 runs): notebooks, simulator, raw measurements, results, and the comparison with the released Vidur simulator |
| [`RESULTS.md`](RESULTS.md), `results/`, `scripts/` | Phase 1: CPU-only runs of the unmodified Vidur simulator, without real-GPU measurements |
| [`FEASIBILITY.md`](FEASIBILITY.md) | Phase 0: feasibility checks |
| `docs/`, `logs/`, `patches/`, `data/` | Phase 0 and Phase 1 report draft, logs, patches to Vidur and Sarathi-Serve, and other files |

## Reproducing the results

No GPU needed; takes about a minute:

    pip install -r requirements.txt
    cd phase2_t4
    python reproduce.py

## License

Code: [MIT](LICENSE). The request samples come from the [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset) and [BurstGPT](https://github.com/HPMLL/BurstGPT) (both CC-BY-4.0).

## Citation

See [`CITATION.cff`](CITATION.cff).
