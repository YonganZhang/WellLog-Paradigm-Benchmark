# WellLog-Paradigm-Benchmark

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Datasets-CC%20BY%204.0-brightgreen.svg)](DATA_LICENSES.md)
[![Journal: SPE Journal](https://img.shields.io/badge/Target%20Journal-SPE%20Journal-8B2942.svg)](#citation)

Official open-science code, verified dual-basin evaluation records, and reproducible plotting suite for the *SPE Journal* study:

> **Comparing Regression and Missing-Channel Reconstruction for Well-Log Recovery**  
> Yongan Zhang, Mingyu Liu, Youzhuang Sun, Yizheng Li, and An Gong

![Paradigm Framework](figures/Fig1_framework.png)

## Key Scientific Findings

1. **Root Cause of Missing-Channel Reconstruction Gains:** Across 18 complete marine wells (FORCE 2020, 264,002 depths) under strict well-grouped five-fold cross-validation, missing-channel reconstruction consistently outperforms terminal-point regression. Controlled stepwise ablation and identical-weight restoration prove that dummy target zeroing adds zero independent gain (predictions coincide to within $10^{-6}\text{ g/cm}^3$); the real advantage arises from **full-window supervision synergized with overlapping-window averaging** at prediction.
2. **Low-Density Reservoir Fidelity:** Overlapping reconstruction delivers consistent gains on **94%** of marine test wells for self-attention architectures, cutting low-density reservoir interval error by **26%** and reducing upward clipping bias by **47%**.
3. **Cross-Basin Generalization & Regime Switching:** Extending evaluation to 18 onshore wells in the Espírito Santo Basin, Brazil (30,931 depths) reveals clear regime switching—overlapping self-attention leads large in-basin marine recovery, compact gated recurrence (GRU) excels under smaller local onshore training, and lightweight pointwise rock-physics networks (SwiGLU) best resist zero-shot cross-basin stratigraphic drift.
4. **Physical Grounding & Multi-Target Robustness:** Excluding borehole trajectory curves while verifying photoelectric-factor (+5.4% error upon removal) and caliper (+2.0%) contributions, alongside multi-target sonic (`DTC`), neutron porosity (`NPHI`), and gamma ray (`GR`) tests, confirms genuine petrophysical grounding.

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
pip install -r requirements.txt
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
