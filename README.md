# Adaptive Voter Model — reproduction code and data

Code and precomputed Monte-Carlo results for the substantially revised
manuscript submitted to *npj Complexity* on social-media recommendation
algorithms, opinion polarization and network fragmentation.

- **Code repository:**<https://github.com/VeiderFa/adaptive-local-voter>
- **Archived code and data:** Zenodo concept DOI
  [10.5281/zenodo.23193500](https://doi.org/10.5281/zenodo.23193500)
  (the release described here is version `v2.0.0`, deposited as a new version
  under the existing concept record; the previous version remains available).

## Model and strategies

The model is a binary-opinion adaptive voter model with node update. Three
link-rewiring mechanisms are compared:

| Code / symbol | Manuscript name | Rule |
|---|---|---|
| `global`, \(p_g\) | random recommendation (benchmark) | uniform non-neighbour |
| `local`, \(p_l\) | social recommendation | uniform distinct two-hop neighbours |
| `community`, \(p_c\) | structural-similarity recommendation | non-neighbours weighted by common-neighbour count |

The structural-similarity series is simulated for \(p_c \le 0.9\); \(p_c=1\) is
not simulated. The WS sweeps additionally include rewiring homophily levels
\(p_h \in \{1.0, 0.9, 0.8, 0.7, 0.6, 0.5\}\). ER and BA are sampled at
\(p_h=1.0\).

## Repository structure

```
src/avm/
  avm_two_state_v2.py       # core AVM dynamics (Numba JIT)
  sweep.py                  # parameter-sweep aggregation
  plots.py                  # polished figure generation
scripts/
  run_sweep.py              # generate results_*_enhanced_sweep_n*.pkl
  make_figures.py           # standard figures from the pkl files
  make_community_comparison.py
  make_homophily_comparison.py
  make_appendix_time_series.py
  make_example_graphs.py    # Fig. 1 final-state montage
  download_data.py          # fetch precomputed pkl files from Zenodo
  raducha_reproduction.py   # comparison with Raducha et al. (q=1) model
  diagnose_strict_noop.py   # diagnostic for empty-candidate no-op rates
  summarize_strict_pilot.py # diagnostic summary for pilot runs
notebooks/
  AVM_Recent_v2.ipynb       # original interactive pipeline (outputs stripped)
data/
  README.md                 # data dictionary and file mapping
  MANIFEST_sha256.txt       # SHA-256, size and filename for the nine files
  Sweep_<NET>_Undirected_Magnetization/   # populated by download_data.py
figures/                    # reference figure PDFs/PNGs
tests/                      # smoke and strict-rewiring tests
Makefile, setup.sh, requirements.txt, pyproject.toml, CITATION.cff, LICENSE
```

The `.pkl` files are not stored in Git because the nine canonical files total
about 2.3 GB and the largest exceed GitHub's normal file-size limit. They are
archived on Zenodo.

## Install

Python 3.12 is required; the pinned Numba/llvmlite versions do not build on
Python 3.13+.

```bash
./setup.sh
source .venv/bin/activate
```

or manually:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Pinned versions in `requirements.txt` are the environment used for the
manuscript results (NumPy 2.1.3, NetworkX 3.4.2, Numba 0.61.0, Matplotlib
3.10.0, SciPy 1.15.2, joblib 1.4.2).

## Quick start

```bash
# 1. fetch the precomputed sweep results from the latest Zenodo version
python scripts/download_data.py --out data

# 2. run the fast test suite (no sweep data required)
make test

# 3. regenerate the manuscript figure assets into figures/
make figures
```

`download_data.py` resolves the latest published version under concept record
`23193500`; it does not hard-code the previous version's record number. Run
`python scripts/download_data.py --info` for the filename map without network
access.

To regenerate one group only:

```bash
make figures-ER             # standard ER figures
make figures-WS             # standard WS figures (including homophily sweeps)
make figures-BA             # standard BA figures
make figures-comparisons    # Fig. 12 + homophily comparison
make figures-appendix       # Figs. 10-11 appendix time series
```

### Figure and data provenance

The canonical data are the three `Sweep_<NET>_Undirected_Magnetization` folders:
for each topology there are `global`, `local` and `community` files
(`results_<strategy>_enhanced_sweep_n100.pkl`). Each file is a nested dict:
`k` (2, 4, ..., 22) -> homophily `h` -> aggregated metrics and histories over
100 realisations. See `data/README.md`.

Key mappings:

| Manuscript item | Data source | Generator |
|---|---|---|
| Final-state overview, Fig. 1 | simulated directly from WS initial graphs | `scripts/make_example_graphs.py` |
| Time-series / cluster / degree / heatmaps | `Sweep_<NET>...` pickles | `scripts/make_figures.py` and `src/avm/plots.py` |
| Structural-similarity comparison, Fig. 12 | all three strategies, \(k=4\), \(p_h=1\) | `scripts/make_community_comparison.py` |
| Homophily comparison | WS \(k=4\), \(p_h\in[1.0,\ldots,0.5]\) | `scripts/make_homophily_comparison.py` |
| Appendix time series (different `k` and `p_h`) | WS pickles | `scripts/make_appendix_time_series.py` |

Reference figures in `figures/` are the versions used during manuscript
preparation. Regenerated figures reproduce the data and layout but may not be
byte- or pixel-identical because of PDF metadata and Matplotlib/font versions.
The final manuscript page composites are produced separately from these figure
assets.

### Regenerating the simulation data from scratch (expensive)

```bash
make sweep-ER    # 11 k-values x 11 p-values x 3 strategies x 100 runs
make sweep-WS    # also homophily 1.0, 0.9, 0.8, 0.7, 0.6, 0.5
make sweep-BA
```

Each parameter set uses 100 independent realisations unless overridden on the
command line. Full sweeps take hours. `make smoke` runs a fast end-to-end
miniature sweep and plot in `/tmp`.

## License and citation

- Code: MIT (`LICENSE`).
- Data/archived output: CC BY 4.0 (as stated on the Zenodo record).
- Citation metadata: `CITATION.cff` (update the version-specific DOI in the
  README after the new Zenodo version is published; the concept DOI is stable).

Contact: Fabian Veider — fabian.veider@uni-graz.at
