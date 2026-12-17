# Adaptive Voter Model — manuscript reproduction
#
# Typical use:
#   1. ./setup.sh                                      # create .venv and install pinned deps
#   2. python scripts/download_data.py --out data      # fetch precomputed results (Zenodo)
#   3. make figures                                    # regenerate manuscript figures
#
# To regenerate the underlying data from scratch (expensive):
#   make sweep-ER sweep-WS sweep-BA
#
PYTHON ?= python
DATA_ER := data/Sweep_ER_Undirected_Magnetization
DATA_WS := data/Sweep_WS_Undirected_Magnetization
DATA_BA := data/Sweep_BA_Undirected_Magnetization

.PHONY: help test smoke download sweep-ER sweep-WS sweep-BA figures \
        figures-ER figures-WS figures-BA figures-example \
        figures-comparisons figures-appendix clean

help:
	@echo "make test                - run the pytest suite"
	@echo "make smoke               - quick end-to-end sweep + figure (tmp dir)"
	@echo "make download            - fetch precomputed pkl files from Zenodo into data/"
	@echo "make sweep-<NET>         - regenerate pkl sweep for ER/WS/BA (long)"
	@echo "make figures             - regenerate all manuscript figure assets"
	@echo "make figures-<NET>       - regenerate standard figures for one topology"
	@echo "make figures-comparisons - regenerate Fig. 12 and homophily comparison"
	@echo "make figures-appendix    - regenerate appendix time-series figures"

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) scripts/run_sweep.py --quick --graph-type ER --out /tmp/avm_smoke
	$(PYTHON) scripts/make_figures.py --data-dir /tmp/avm_smoke --network ER \
		--figures homophily --out /tmp/avm_smoke/figures --num-agents 30

# --- data ------------------------------------------------------------------------
download:
	$(PYTHON) scripts/download_data.py --out data

# --- data generation (expensive) -------------------------------------------------
sweep-ER:
	$(PYTHON) scripts/run_sweep.py --graph-type ER --out $(DATA_ER) \
		--search-list global local community

sweep-WS:
	$(PYTHON) scripts/run_sweep.py --graph-type WS --out $(DATA_WS) \
		--homo-list 1.0 0.9 0.8 0.7 0.6 0.5 \
		--search-list global local community

sweep-BA:
	$(PYTHON) scripts/run_sweep.py --graph-type BA --out $(DATA_BA) \
		--search-list global local community

# --- figures ---------------------------------------------------------------------
figures: figures-ER figures-WS figures-BA figures-example figures-comparisons figures-appendix

# Panel-letter offsets: ER 0, WS 3, BA 6 so stacked figures continue a,b,c...
figures-ER:
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_ER) --network ER --figures homophily --out figures --label-offset 0
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_ER) --network ER --figures echo --out figures --label-offset 0
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_ER) --network ER --figures degree --out figures --label-offset 0
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_ER) --network ER --figures heatmaps --out figures --heatmap-start-letter 0

figures-WS:
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_WS) --network WS --figures homophily --out figures --label-offset 0
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_WS) --network WS --figures echo --out figures --label-offset 3
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_WS) --network WS --figures degree --out figures --label-offset 3
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_WS) --network WS --figures heatmaps --out figures --heatmap-start-letter 0

figures-BA:
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_BA) --network BA --figures echo --out figures --label-offset 6
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_BA) --network BA --figures degree --out figures --label-offset 6
	$(PYTHON) scripts/make_figures.py --data-dir $(DATA_BA) --network BA --figures heatmaps --out figures --heatmap-start-letter 6

figures-example:
	$(PYTHON) scripts/make_example_graphs.py --out figures

figures-comparisons:
	$(PYTHON) scripts/make_community_comparison.py --data-dir data --out figures
	$(PYTHON) scripts/make_homophily_comparison.py --data-dir data --out figures

figures-appendix:
	$(PYTHON) scripts/make_appendix_time_series.py --data-dir $(DATA_WS) --out figures

clean:
	rm -rf /tmp/avm_smoke figures/_generated .pytest_cache
