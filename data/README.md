# Data

This directory holds pointers and documentation for the precomputed
Monte-Carlo sweep results used to generate the manuscript figures. The `.pkl`
files are **not stored in Git**: the nine canonical files total about 2.3 GB,
and the largest files exceed normal GitHub file limits. They are archived in
the versioned Zenodo deposit under the concept DOI
[10.5281/zenodo.23193500](https://doi.org/10.5281/zenodo.23193500). The release
described here is the new `v2.0.0` version under that concept record.

## Fetch

```bash
python scripts/download_data.py --out data
python scripts/download_data.py --info   # offline filename map
```

The download script resolves the latest published version through the Zenodo
API. The nine canonical files (three topologies x three recommendation rules)
have SHA-256 checksums in `MANIFEST_sha256.txt`.

## Expected layout and Zenodo names

All files use the local basename
`results_{global,local,community}_enhanced_sweep_n100.pkl` inside their
network folder. On Zenodo they are stored with a network prefix:

| Zenodo filename | Local path |
|---|---|
| `ER_results_global_enhanced_sweep_n100.pkl` | `data/Sweep_ER_Undirected_Magnetization/results_global_enhanced_sweep_n100.pkl` |
| `ER_results_local_enhanced_sweep_n100.pkl` | `data/Sweep_ER_Undirected_Magnetization/results_local_enhanced_sweep_n100.pkl` |
| `ER_results_community_enhanced_sweep_n100.pkl` | `data/Sweep_ER_Undirected_Magnetization/results_community_enhanced_sweep_n100.pkl` |
| `WS_results_global_enhanced_sweep_n100.pkl` | `data/Sweep_WS_Undirected_Magnetization/results_global_enhanced_sweep_n100.pkl` |
| `WS_results_local_enhanced_sweep_n100.pkl` | `data/Sweep_WS_Undirected_Magnetization/results_local_enhanced_sweep_n100.pkl` |
| `WS_results_community_enhanced_sweep_n100.pkl` | `data/Sweep_WS_Undirected_Magnetization/results_community_enhanced_sweep_n100.pkl` |
| `BA_results_global_enhanced_sweep_n100.pkl` | `data/Sweep_BA_Undirected_Magnetization/results_global_enhanced_sweep_n100.pkl` |
| `BA_results_local_enhanced_sweep_n100.pkl` | `data/Sweep_BA_Undirected_Magnetization/results_local_enhanced_sweep_n100.pkl` |
| `BA_results_community_enhanced_sweep_n100.pkl` | `data/Sweep_BA_Undirected_Magnetization/results_community_enhanced_sweep_n100.pkl` |

Strategy labels follow the manuscript: `global` is the random recommendation
benchmark (\(p_g\)), `local` is social recommendation (\(p_l\)), and `community`
is structural-similarity recommendation (\(p_c\)). The community sweeps stop at
\(p_c=0.9\); \(p_c=1\) is not simulated.

## Structure of each pickle

Top-level keys are average degrees `k` in `(2, 4, ..., 22)`. The next key is
the rewiring homophily `h` (`1.0` for ER and BA; `1.0, 0.9, 0.8, 0.7, 0.6, 0.5`
for WS). Each cell is a dict containing `phi_list` and arrays indexed in the
same order as `phi_list`:

- `convergence_probability`: fraction of the 100 realisations that converged;
- `avg_convergence_times`, `std_convergence_times`: convergence time statistics;
- `avg_final_homogeneous_components`, `std_final_homogeneous_components`:
  echo-chamber count \(EC\);
- `avg_final_polarization`, `std_final_polarization`: final population
  magnetization \(|M|=|N_1-N_0|/N\);
- `avg_wcc_dist[phi]`, `std_wcc_dist[phi]`: average size distribution of
  weakly connected components (index `i` corresponds to component size `i+1`);
- histories over time (for plotting): `avg_ind_homophily_history`,
  `avg_polarization_history`, `avg_homogeneous_component_history`,
  `avg_final_degree_dist`, and their `std_*` counterparts.

The largest-component size \(s_1\) used in the manuscript is derived from
`avg_wcc_dist`: it is the largest size with non-zero average occupancy divided
by \(N=100\). The error bars for \(s_1\) are estimated from the component-size
distribution (16th-84th percentile half-width); the exact helper appears in
`scripts/make_community_comparison.py` and `src/avm/plots.py`.

## Regenerate from scratch

```bash
make sweep-ER
make sweep-WS
make sweep-BA
```

Full sweeps take hours. See the repository `README.md` for environment details
and figure-regeneration targets.
