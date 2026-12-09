# VNN-COMP 2026 results

`final_results.csv` holds the final results of VNN-COMP 2026: one row per benchmark and tool, for the
top tools of the competition and for CORA++ on two machines.

| Column | Meaning |
|---|---|
| `benchmark` | the VNN-COMP 2026 benchmark |
| `tool` | `alpha-beta-CROWN`, `CORA`, `PyRAT`, `vibecheck`, `CORA++ A100` or `CORA++ laptop` |
| `instances` | the benchmark's instances |
| `verified`, `falsified` | the correct `holds` and `violated` results of the official scoring |
| `unknown` | the rest: unknown, timeouts, errors, and incorrect results (penalties) |
| `score` | the official score of the tool on the benchmark, 0 to 100 (100 for the best tool) |

- **The scoring:**
  - One run of the official VNN-COMP 2026 scoring (`process_results.py`) over the submitted results of
    all tools, with the two CORA++ runs added as two more tools.
  - Both machines are scored in the same field, so every score is normalized against the same best
    tool. On a benchmark where a CORA++ run is the best, the other tools' scores are rescaled by it.
  - The counts are those of the scoring's per-benchmark tables.
  - A tool without a row did not enter the benchmark.
- **Machines:**
  - A100: an NVIDIA A100 (PCIe, 40 GB) with two Xeon Platinum 8380, 8 CPU threads per instance.
  - Laptop: an Intel i7-11800H with an RTX 3080 Laptop GPU (16 GB).
- **The paper's tables:** `scripts/paper/vnn_table.py` writes them from this file:
  - `docs/paper/generated/vnn-comp-table.tex`, both machines;
  - `docs/paper/generated/vnn-comp-summary.tex`, the A100 alone.

`input_dims.csv` holds each benchmark's input dimension (the n of the paper): the fewest and most inputs
`X_i` that a property of version 1.0 declares. `python3 scripts/paper/vnn_table.py --input-dims DIR` writes
it from a checkout of the benchmarks.

## The dev sets

- All development and tuning used our own two dev sets, seeds 1001 and 1002 of every benchmark, never the
  official instances.
- `examples/vnncomp/make_dev_set.py` generates them. `freeze_dev_sets.py` writes and verifies a release's
  `MANIFEST.json`, and `run_dev_set.py` runs a tool on them.
- The instances themselves stay outside the repository. See "Instances" in `docs/nn_verification.md`.
