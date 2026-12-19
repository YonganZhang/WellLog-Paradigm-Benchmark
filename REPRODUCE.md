# Reproduction Guide

## 1. Environment Setup
```bash
pip install -r requirements.txt
```

## 2. Download Public Datasets (CC BY 4.0)
- **FORCE 2020 (Norway):** https://doi.org/10.5281/zenodo.4351155
- **Espírito Santo Basin (Brazil):** https://doi.org/10.5281/zenodo.10680486

Place the Brazilian CSV at `data/espirito_santo_full_df.csv` (or export `BRAZIL_DATASET_CSV=/path/to/full_df.csv`), and run `python3 src/acquire.py` to fetch and build the FORCE 2020 well-grouped 5-fold splits.

## 3. Verify Aggregated Results & Reproduce Figures
All verified 5-fold FORCE 2020 (865 fits) and Espírito Santo zero-shot/local CV tables are provided directly in `results/` for immediate inspection without GPU retraining:
```bash
bash code_ocean/run
```
