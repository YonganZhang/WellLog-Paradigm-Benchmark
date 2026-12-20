# WellLog-Paradigm-Benchmark

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Datasets-CC%20BY%204.0-brightgreen.svg)](DATA_LICENSES.md)
[![Journal: SPE Journal](https://img.shields.io/badge/Target%20Journal-SPE%20Journal-8B2942.svg)](#citation)

Official open-science code, verified dual-basin evaluation records, and reproducible plotting suite for the *SPE Journal* study:

> **Comparing Regression and Missing-Channel Reconstruction for Well-Log Recovery**  
> Yongan Zhang, Mingyu Liu, Youzhuang Sun, Yizheng Li, and An Gong

![Paradigm Framework](figures/Fig1_framework.png)

## Which outputs to use

Use `results/outer_test_*.csv` for held-out FORCE wells and `results/external18/` for Brazil. The older FORCE summary tables and workbooks are development records from the validation rotation. Each outer prediction comes from a fold that excluded that well from both fitting and checkpoint selection. The 18-well cohort had been used for development across rotations. The external basin is a separate experiment.

The offline verifier rebuilds the primary summaries from seed and well records, checks support and paired tests, and validates file digests. See [REPRODUCE.md](REPRODUCE.md) for the separate raw-data and model workflows. Raw logs and model weights are excluded.

## Repository Structure

```text
WellLog-Paradigm-Benchmark/
├── src/                  # Unified 4-setting modeling framework, encoders, trainers & tests
├── results/              # Complete verified dual-basin metrics, well-level CSVs & workbooks
│   └── external18/       # Espírito Santo zero-shot transfer & local 5-fold CV tables
├── scripts/              # Publication figure reproduction script (Figs. 2–7)
├── figures/              # High-resolution manuscript figures (Figs. 1–7)
├── code_ocean/           # Containerized Dockerfile & verification entrypoint
├── DATA_LICENSES.md      # Upstream CC BY 4.0 dataset attributions & DOIs
├── REPRODUCE.md          # Step-by-step environment & reproduction instructions
└── requirements.txt      # Python dependencies
```

## Quick Verification

```bash
python3 -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3
bash code_ocean/run
```

## Public Datasets

- **FORCE 2020 (Norwegian North Sea Marine, CC BY 4.0):** [10.5281/zenodo.4351155](https://doi.org/10.5281/zenodo.4351155)
- **Espírito Santo Basin (Brazilian Onshore, CC BY 4.0):** [10.5281/zenodo.10680486](https://doi.org/10.5281/zenodo.10680486)

## Citation

```bibtex
@article{zhang2026welllogparadigm,
  title   = {Comparing Regression and Missing-Channel Reconstruction for Well-Log Recovery},
  author  = {Zhang, Yongan and Liu, Mingyu and Sun, Youzhuang and Li, Yizheng and Gong, An},
  journal = {SPE Journal},
  year    = {2026},
  note    = {Manuscript SJ-1026-0198, under revision}
}
```
