# Reproduction guide

## Verify the release offline

Use Python 3.10 on Linux. Run the commands from the repository root. The verifier itself resolves the data directory relative to its own file. It reads the published tables without importing any training modules.

```bash
python3 -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3
bash code_ocean/run
```

The same check is the entry point of `docker build -f code_ocean/Dockerfile .`. It recomputes FORCE and Brazil primary summaries and paired FORCE contrasts. It checks the supplied seed measurements, predictive parity records, Well 7 diagnostics and file hashes. Recreating each depth prediction requires the separate model workflow below.

## Prepare a fresh run

Use a clean checkout and a separate environment. For GPU training install a compatible CUDA build of PyTorch first. The data preparation and registry work on CPU. Training checkpoints and the raw measurement archives are excluded from this repository. Only open checkpoints and pickles that you produced and trust.

```bash
python3 -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 src/acquire.py
python3 src/build.py
python3 src/audit_data.py
python3 src/brazil.py
python3 src/registry.py
python3 src/basin.py
```

[FORCE](https://doi.org/10.5281/zenodo.4351156) uses the pinned competition training archive and LAS reference checked by `acquire.py`. To work offline put `train.zip` and `las.zip` in `src/raw/` before running it. For [Brazil](https://doi.org/10.5281/zenodo.10680486) put the original `full_df.csv` at `data/espirito_santo_full_df.csv` or set `BRAZIL_DATASET_CSV` to its absolute path. The Brazil preparation and basin commands can be omitted for FORCE alone. Keep source code, package versions and generated manifests unchanged after registration.

## Optional model regeneration

The commands in this section train models and can require substantial GPU time. They are separate from offline verification. The FORCE pilot is part of the core. Run one worker at a time. Each invocation resumes incomplete runs. Repeat the corresponding dispatch command if its time allowance expires before the evaluation succeeds.

```bash
set -e
for stage in cpu pilot core targets; do
    python3 src/dispatch.py --stage "$stage" --seconds 86400 --resume
    python3 src/evaluate.py "$stage"
done
```

The optional `length` and `sensitivity` stages use the same interface. They belong to the archived development experiments. Model selection uses validation wells. The separate outer reader verifies the fold-specific training scalers and frozen choices, then scores the remaining wells. The audit requires a complete set of 540 neural and 55 baseline runs, along with their local registry. Never mix registries or reuse an output folder across experiments.

```bash
python3 src/outer/outer.py audit
python3 src/outer/outer.py cpu
python3 src/outer/outer.py neural-cpu
python3 src/outer/attribute.py
python3 src/outer/metrics.py
```

The release used CPU inference. Substitute `gpu` for `neural-cpu` to run the neural models on CUDA. The default output is `src/outer/work/`. Set `OUTER_DIR` to a fresh absolute path for each experiment. Compare regenerated tables by keys and numeric tolerance. Machine-specific run hashes and floating-point kernels can differ.

## Brazil stages

The three-input sensitivity removes both DT and RESD. NPHI percentages are divided by 100. DT is used as a sonic proxy, and RESD as the documented deep-resistivity proxy. Acoustic wave type and resistivity unit equivalence remain uncertain. The sensitivity therefore retrains the relevant three-input source controls and local models.

```bash
python3 src/basin_fit.py source3
python3 src/basin_fit.py zero
python3 src/basin_score.py zero
python3 src/basin_fit.py local
python3 src/basin_score.py local
```

The default device is CUDA. Pass `--device cpu` to a basin fit command for CPU execution. The zero stage uses frozen source models without fitting. It seals predictions before scoring. The local stage checks the zero-shot seal before any local fitting. Both use the same 30,931 scored depths from the 18-well cohort. The outputs go to `src/external18/`. Each Brazil summary weights wells equally after averaging run metrics within well.

## FORCE table conventions

* Outer folds rotate by well. Fold k is held out, fold (k+1) mod 5 is validation, and the other three provide training observations. The procedure is a retrospective evaluation on an existing development cohort. It does not establish independence from all earlier research decisions.
* A is Reg-Terminal, B is dense terminal, C is dense overlap. RegCenter and DenseCenter are the two centered readouts. Imp-Masked has three explicit readouts. The archived Persistence identifier denotes the training-fold mean (zero standardized target). Gardner uses the DTC proxy with train-mean filling.
* Each core RMSE, MAE, bias and R² is first calculated for one seed and well. R² uses that well's observed target mean. Average metrics over seeds within well, then weight wells equally. SD uses sample denominators. Seed SD averages within-well seed SDs and is blank for single runs. Fold SD uses five within-fold well averages. Target-specific label gaps are excluded on matched support.
* Paired RMSE effects are left minus right. Equal7 averages the seven backbone errors within each well. Bootstrap intervals resample 18 wells 10,000 times using PCG64 seed 20261219. The two-sided signed-rank tests have Holm adjustments within the named family, across all contrasts, and across seven backbones for each applicable contrast. Spatial dependence limits interpretation.
* Tail diagnostics average predictions across seeds before computing errors. The low range uses observed RHOB below 2.20 g/cm³. Pooled and equally weighted nonempty wells are separate. Lithology codes 30000, 65000, 65030 and 90000 identify sandstone, shale, sandstone/shale and coal. Sandstone density-porosity error in percentage points is −100 times density error divided by (2.65 − 1.00), conditional on fixed matrix and fluid densities. No independent porosity measurements enter this conversion.
* Grouped Shapley uses all 32 coalitions of the five inputs, replacing each curve's value, availability and any summaries jointly with training-fold design-column medians. Shares normalize the equal-well mean absolute contributions for each model and context. These are prediction attributions under a fixed reference.

[Official FORCE lithology codebook](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition/blob/c8d01ee92c1c8e1ecba36f96cca6ea7b689338a1/lithology_competition/data/starter_notebook.ipynb)
