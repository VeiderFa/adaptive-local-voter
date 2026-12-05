"""Figure generation for the adaptive voter model manuscript.

Generalised to an arbitrary subset of rewiring strategies
(``global``, ``local``, ``community``).  The plotting logic is a direct
extension of the original notebook cells; each function now loops over the
strategies present in the ``results`` dictionary.

Figures produced
----------------
* ``homophily_polarization_echo_chambers_<NET>_n<N>_k<k>_homo<h>.pdf``
  (3 x n_mech panels: homophily H, magnetization |M|, echo chambers EC+1)
* ``degree_distributions_<NET>_n<N>_k<k>_homo<h>_semilog.pdf``
* ``echo_chamber_distribution_nonisolated_<NET>_k<k>_homo<h>.pdf``
* ``combined_heatmaps_largest_component_<NET>_homo<h>_linearscale.pdf``
"""

from __future__ import annotations

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Strategy metadata / helpers
# ---------------------------------------------------------------------------
STRATEGY_ORDER = ("global", "community", "local")
STRATEGY_SYMBOL = {"global": "p_g", "local": "p_l", "community": "p_c"}
STRATEGY_CMAP = {"global": "summer", "local": "autumn", "community": "winter"}
STRATEGY_PALETTE = {
    "global": ["#90EE90", "#9ACD32", "#228B22", "#006400", "#00BE00",
               "#7CFC00", "#00FF00", "#ADFF2F", "#3B6B53", "#008000"],
    "local": ["#FFB6C1", "#FF69B4", "#FF1493", "#DC143C", "#B22222",
              "#FF0000", "#8B0000", "#CD5C5C", "#F08080", "#FF4500"],
    "community": ["#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08519C",
                  "#3182BD", "#1F77B4", "#AEC7E8", "#7FB3D5", "#08306B"],
}


def _available_strategies(results):
    """Return the strategies present in ``results`` in canonical order."""
    return [s for s in STRATEGY_ORDER if s in results]


def _strategy_phis(results, strategy, k_val, homo_val):
    """The phi values actually simulated for a given strategy/cell."""
    return list(results[strategy][k_val][homo_val].get("phi_list", []))


def _phi_color(strategy, phi_val, index):
    if phi_val == 0.0:
        return "black"
    palette = STRATEGY_PALETTE.get(strategy, STRATEGY_PALETTE["global"])
    return palette[index % len(palette)]


def _cmap_colors(strategy, n):
    if strategy == "community":
        cmap = plt.get_cmap("winter")
    elif strategy == "global":
        cmap = plt.get_cmap("summer")
    else:
        cmap = plt.get_cmap("autumn")
    n = max(n, 1)
    return [cmap(i / n) for i in range(n)]


def _panel_letter(i: int) -> str:
    """Return ``(a)``, ``(b)``, ... for a 0-based index (wraps after z)."""
    return f"{chr(ord('a') + i % 26)})"


def _label_panel(ax, i: int, fontsize: int = 18):
    """Place a bold sans-serif panel letter at the top-left of an axes."""
    ax.text(-0.12, 1.08, _panel_letter(i), transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="top", ha="left",
            fontfamily="sans-serif")


def _network_box(ax, network_type, label_position="top right", fontsize=20):
    network_labels = {"ER": "ER", "WS": "WS", "BA": "BA", "HK": "HK"}
    label_text = network_labels.get(network_type, network_type)
    label_positions = {
        "top left": (0.05, 0.95), "top right": (0.95, 0.95),
        "bottom left": (0.05, 0.05), "bottom right": (0.95, 0.05),
        "center left": (0.05, 0.5), "center right": (0.95, 0.5),
    }
    x_pos, y_pos = label_positions.get(label_position, (0.95, 0.95))
    ax.text(
        x_pos, y_pos, label_text, transform=ax.transAxes,
        fontsize=fontsize, fontweight="bold",
        ha="right" if "right" in label_position else "left",
        va="top" if "top" in label_position else "bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )


# ---------------------------------------------------------------------------
# Degree distributions
# ---------------------------------------------------------------------------
def plot_combined_degree_distributions(
    results,
    k_val,
    homo_val=0.9,
    network_type="ER",
    phi_values=(0, 0.3, 0.5, 1.0),
    label_position="top right",
    log_x=False,
    log_y=False,
    num_agents=100,
    out_dir=".",
    label_offset=0,
):
    """Combined degree distributions for each rewiring strategy."""
    strategies = _available_strategies(results)
    n_mech = len(strategies)
    fig, axes = plt.subplots(1, n_mech, figsize=(7 * n_mech, 6), squeeze=False)
    axes = axes[0]

    plt.rc("font", family="serif")
    markers = ["s", "^", "D", "v", "<", "o", "P", "*", "X", "h"]

    for col, strategy in enumerate(strategies):
        ax = axes[col]
        phi_list = _strategy_phis(results, strategy, k_val, homo_val)
        cell = results[strategy][k_val][homo_val]
        for i, phi_i in enumerate(phi_values):
            if phi_i not in phi_list:
                continue
            final_dist = cell["avg_final_degree_dist"][phi_i]
            final_dist_norm = np.array(final_dist) / num_agents
            final_std = cell["std_final_degree_dist"][phi_i]
            final_std_norm = np.array(final_std) / num_agents
            degrees = np.arange(len(final_dist_norm))
            mask = final_dist_norm > 0
            fd = degrees[mask]
            fdist = final_dist_norm[mask]
            fstd = final_std_norm[mask]
            if len(fd) == 0:
                continue
            if log_y:
                rel_error = np.where(fdist > 0, fstd / fdist, 0)
                rel_error = np.minimum(rel_error, 0.9)
                y_upper = fdist * (1 + rel_error)
                y_lower = fdist * np.maximum(1 - rel_error, 0.01 * fdist)
                yerr = [fdist - y_lower, y_upper - fdist]
            else:
                yerr = fstd
            color = _phi_color(strategy, phi_i, i)
            ax.errorbar(
                fd, fdist, yerr=yerr,
                marker=markers[i % len(markers)], markersize=6, linestyle="",
                linewidth=2, color=color, alpha=0.8, capsize=3, capthick=1,
                elinewidth=1, label=rf"${STRATEGY_SYMBOL[strategy]} = {phi_i}$",
            )

        ax.set_xlabel(r"$k_i$", fontsize=20)
        if col == 0:
            ax.set_ylabel(r"$P(k_i)$", fontsize=20)
        ax.grid(True, alpha=0.3)
        if log_x:
            ax.set_xscale("log")
            ax.set_xlim(0.8, num_agents)
        else:
            ax.set_xlim(-0.5, 50)
        if log_y:
            ax.set_yscale("log")
            ax.set_ylim(5e-6, 1.5)
        else:
            ax.set_ylim(-0.01, 0.55)
        ax.legend(loc="center right", bbox_to_anchor=(0.5, 0.42, 0.5, 0.5))

    _network_box(axes[0], network_type, label_position)
    for i, ax in enumerate(axes):
        _label_panel(ax, label_offset + i, fontsize=18)

    plt.tight_layout()
    scale_suffix = ""
    if log_x and log_y:
        scale_suffix = "loglog"
    elif log_y:
        scale_suffix = "semilog"
    elif log_x:
        scale_suffix = "logx"
    filename = (
        f"degree_distributions_{network_type}_n{num_agents}_k{k_val}"
        f"_homo{homo_val}_{scale_suffix}.pdf"
    )
    plt.savefig(os.path.join(out_dir, filename), dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}")
    return filename


# ---------------------------------------------------------------------------
# Homophily / magnetization / echo chambers over time
# ---------------------------------------------------------------------------
def plot_homophily_polarization_echo_chambers(
    results,
    network_type="ER",
    k_val=4,
    homo_val=1.0,
    out_dir=".",
    num_agents=100,
    n_steps=100,
    steps_val=1_000_000,
    phi_samples=(0, 0.3, 0.5, 0.7, 1),
    label_offset=0,
):
    """3 x n_mech time-evolution panel: H, |M| and EC+1 per strategy."""
    plt.rc("axes", prop_cycle=plt.rcParams["axes.prop_cycle"])
    plt.style.use("seaborn-v0_8-whitegrid")

    strategies = _available_strategies(results)
    n_mech = len(strategies)
    fig, axs = plt.subplots(3, n_mech, figsize=(10 * n_mech, 12), sharex=True)
    axs = np.array(axs).reshape(3, n_mech)

    add_size = 7
    TICK_SIZE = 15 + add_size
    LABEL_SIZE = 18 + add_size
    LEGEND_SIZE = 10 + add_size
    LINE_WIDTH = 3

    measure_specs = [
        # (row, data keys, transform, ylabel, ylim, logy)
        ("avg_ind_homophily_history", "std_ind_homophily_history",
         0.0, r"$H$", (-0.05, 1.05), False),
        ("avg_polarization_history", "std_polarization_history",
         0.0, r"$|M|$", (-0.05, 1.05), False),
        ("avg_homogeneous_component_history", "std_homogeneous_component_history",
         1.0, r"$EC+1$", (0.5, 1.05 * num_agents), True),
    ]

    for col, strategy in enumerate(strategies):
        cell = results[strategy][k_val][homo_val]
        avail = set(cell.get("phi_list", []))
        phis = [p for p in phi_samples if p in avail]
        colors = _cmap_colors(strategy, len(phis))

        for row, (avg_key, std_key, shift, ylabel, ylim, logy) in enumerate(measure_specs):
            ax = axs[row, col]
            for phi_i, color in zip(phis, colors):
                avg = np.array(cell[avg_key][phi_i]) + shift
                std = np.array(cell[std_key][phi_i]) + shift
                lower = np.clip(avg - std, ylim[0], None)
                upper = avg + std
                time_steps = np.arange(0, len(avg) * n_steps, n_steps)
                plot_color = "black" if phi_i == 0 else color
                label = rf"${STRATEGY_SYMBOL[strategy]} = {phi_i:.1f}$"
                ax.plot(time_steps, avg, color=plot_color,
                        linewidth=LINE_WIDTH, label=label)
                ax.fill_between(time_steps, lower, upper, color=plot_color,
                                alpha=0.2, linewidth=0)
            ax.set_ylim(ylim)
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE)
            if row == 0:
                ax.legend(frameon=True, framealpha=1, fontsize=LEGEND_SIZE,
                          loc="lower right")
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
            if row == 2:
                ax.set_xlabel(r"$t$", fontsize=LABEL_SIZE)

    for ax in axs.flat:
        ax.set_xlim(n_steps, steps_val)

    plt.tight_layout(pad=3.0)
    for i, ax in enumerate(axs.flat):
        _label_panel(ax, label_offset + i, fontsize=18)
    fig.align_ylabels(axs[:, 0])

    filename = (
        f"homophily_polarization_echo_chambers_{network_type}_n{num_agents}"
        f"_k{k_val}_homo{homo_val}.pdf"
    )
    plt.savefig(os.path.join(out_dir, filename), bbox_inches="tight", dpi=400)
    plt.close(fig)
    print(f"Saved {filename}")
    return filename


# ---------------------------------------------------------------------------
# Echo-chamber size distribution
# ---------------------------------------------------------------------------
def plot_echo_chamber_distribution(
    results,
    k_val,
    homo_val,
    output_dir,
    network_type="ER",
    isolated=False,
    label_position="top right",
    num_agents=100,
    label_offset=0,
):
    """Echo-chamber size distribution, one panel per strategy."""
    strategies = _available_strategies(results)
    n_mech = len(strategies)
    fig, axes = plt.subplots(1, n_mech, figsize=(10 * n_mech, 8), squeeze=False)
    axes = axes[0]
    TICK_SIZE = 24
    LABEL_SIZE = 24
    LEGEND_SIZE = 24

    def get_clipped_errors(freqs, errs):
        freqs = np.clip(freqs, 0, 1)
        lower_err = np.minimum(errs, freqs)
        upper_err = np.minimum(errs, 1 - freqs)
        return np.vstack([lower_err, upper_err])

    def process_data(avg_dist, std_dist):
        if isolated is False:
            mask = np.arange(len(avg_dist)) >= 1
        else:
            mask = np.arange(len(avg_dist)) >= 0
        total = np.sum(avg_dist[mask])
        if total > 0:
            avg_norm = np.zeros_like(avg_dist)
            avg_norm[mask] = avg_dist[mask] / total
            std_norm = std_dist / total
        else:
            avg_norm = np.zeros_like(avg_dist)
            std_norm = std_dist
        nz = np.where((avg_norm > 0) & mask)[0]
        sizes = (nz + 1) / num_agents
        return sizes, avg_norm[nz], std_norm[nz]

    for col, strategy in enumerate(strategies):
        ax = axes[col]
        cell = results[strategy][k_val][homo_val]
        phis = list(cell.get("phi_list", []))
        if len(phis) >= 4:
            sel = [phis[0], phis[len(phis) // 4], phis[len(phis) // 2], phis[-1]]
        else:
            sel = phis
        # de-duplicate while preserving order
        seen = set()
        sel = [p for p in sel if not (p in seen or seen.add(p))]
        colors = _cmap_colors(strategy, len(sel))

        for i, phi in enumerate(sel):
            sizes, freqs, errs = process_data(
                cell["avg_wcc_dist"][phi], cell["std_wcc_dist"][phi]
            )
            yerr = get_clipped_errors(freqs, errs)
            ax.errorbar(sizes, freqs, yerr=yerr, fmt="o", markersize=8, capsize=4,
                        color=("black" if phi == 0 else colors[i]), alpha=0.8,
                        label=rf"${STRATEGY_SYMBOL[strategy]}={np.round(phi, 1)}$")

        ax.set_xlabel(r"$s_i$", fontsize=LABEL_SIZE)
        if col == 0:
            ax.set_ylabel(r"$P(s_i)$", fontsize=LABEL_SIZE)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, which="both", ls="--", alpha=0.3)
        ax.legend(fontsize=LEGEND_SIZE, framealpha=0.9, loc="upper left")
        ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE)

    _network_box(axes[0], network_type, label_position, fontsize=34)
    for i, ax in enumerate(axes):
        _label_panel(ax, label_offset + i, fontsize=18)

    plt.tight_layout()
    isolation_suffix = "nonisolated" if not isolated else "all"
    filename = f"echo_chamber_distribution_{isolation_suffix}_{network_type}_k{k_val}_homo{homo_val}.pdf"
    plt.savefig(os.path.join(output_dir, filename), bbox_inches="tight", dpi=400)
    plt.close(fig)
    print(f"Saved {filename}")
    return filename


# ---------------------------------------------------------------------------
# Heatmaps (largest component s1 and convergence time tau)
# ---------------------------------------------------------------------------
def plot_heatmaps(
    results,
    network_type="ER",
    homo_val_heatmap=1.0,
    out_dir=".",
    num_agents=100,
    k_val_list=None,
    phi_list=None,
    use_log_scale_convergence=False,
    start_letter=0,
):
    """2 x n_mech heatmaps of largest-component size s1 and convergence time tau.

    Top row: s1 per strategy; bottom row: convergence time tau per strategy.
    ``start_letter`` offsets the panel letters so several heatmaps can be
    combined into one figure without repeating letters.
    """
    strategies = _available_strategies(results)
    n_mech = len(strategies)
    fig, axs = plt.subplots(2, n_mech, figsize=(10 * n_mech, 16),
                            sharex="col", sharey="row", squeeze=False)
    plt.subplots_adjust(hspace=0.1, wspace=0.15)

    size_increase = 6
    TICK_SIZE = 20 + size_increase
    LABEL_SIZE = 20 + size_increase
    TITLE_SIZE = 22 + size_increase
    log_scale_min_threshold = 1e-3

    if k_val_list is None:
        k_val_list = sorted(results[strategies[0]].keys())
    k_values = np.array(k_val_list)

    def phis_for(strategy):
        if phi_list is not None:
            avail = set(_strategy_phis(results, strategy, k_values[0], homo_val_heatmap))
            return [p for p in phi_list if p in avail]
        return _strategy_phis(results, strategy, k_values[0], homo_val_heatmap)

    # Largest-component size (top row)
    im_s1 = None
    for col, strategy in enumerate(strategies):
        ax = axs[0, col]
        phis = phis_for(strategy)
        phi_grid, k_grid = np.meshgrid(np.array(phis), k_values)
        sizes = np.zeros_like(phi_grid)
        for i, k_val in enumerate(k_values):
            for j, phi_val in enumerate(phis):
                wcc = results[strategy][k_val][homo_val_heatmap]["avg_wcc_dist"][phi_val]
                nz = np.nonzero(wcc)[0]
                largest = (nz[-1] + 1) if len(nz) > 0 else 0
                sizes[i, j] = largest / num_agents
        im_s1 = ax.pcolormesh(phi_grid, k_grid, sizes, cmap="magma",
                              vmin=0, vmax=1, shading="auto")
        ax.set_xticks(phis)
        ax.set_yticks(k_values)
        ax.tick_params(axis="both", labelsize=TICK_SIZE)
        if col == 0:
            ax.set_ylabel(r"$k_{avg}$", fontsize=LABEL_SIZE)
        _network_box(ax, network_type, "top right", fontsize=28)

    # Convergence time (bottom row), shared colour scale
    tau_arrays = {}
    all_valid = []
    for strategy in strategies:
        phis = phis_for(strategy)
        strat_phis = _strategy_phis(results, strategy, k_values[0], homo_val_heatmap)
        idx = [strat_phis.index(p) for p in phis]
        arr = np.zeros((len(k_values), len(phis)))
        for i, k_val in enumerate(k_values):
            conv = results[strategy][k_val][homo_val_heatmap]["avg_convergence_times"]
            arr[i, :] = np.asarray(conv)[idx]
        tau_arrays[strategy] = (phis, arr)
        all_valid.append(arr[arr > 0])
    all_valid = np.concatenate(all_valid) if all_valid else np.array([0.0])
    valid_conv_times = all_valid[all_valid > 0]
    if len(valid_conv_times) == 0:
        valid_conv_times = np.array([1.0])

    im_tau = None
    if use_log_scale_convergence:
        from matplotlib.colors import LogNorm
        vmin_log = max(log_scale_min_threshold, np.min(valid_conv_times))
        vmax_log = np.max(valid_conv_times)
        norm = LogNorm(vmin=vmin_log, vmax=vmax_log)
    else:
        norm = None

    for col, strategy in enumerate(strategies):
        ax = axs[1, col]
        phis, arr = tau_arrays[strategy]
        phi_grid, k_grid = np.meshgrid(np.array(phis), k_values)
        plot_arr = arr
        if use_log_scale_convergence:
            plot_arr = np.where(arr > 0, np.maximum(arr, log_scale_min_threshold),
                                log_scale_min_threshold)
        if norm is not None:
            im_tau = ax.pcolormesh(phi_grid, k_grid, plot_arr, cmap="viridis",
                                   norm=norm, shading="auto")
        else:
            im_tau = ax.pcolormesh(phi_grid, k_grid, plot_arr, cmap="viridis",
                                   vmin=0, vmax=np.max(valid_conv_times),
                                   shading="auto")
        ax.set_xticks(phis)
        ax.set_yticks(k_values)
        ax.tick_params(axis="both", labelsize=TICK_SIZE)
        ax.set_xlabel(rf"${STRATEGY_SYMBOL[strategy]}$", fontsize=LABEL_SIZE)
        if col == 0:
            ax.set_ylabel(r"$k_{avg}$", fontsize=LABEL_SIZE)

    cbar_ax1 = fig.add_axes([0.92, 0.55, 0.02, 0.35])
    cbar1 = fig.colorbar(im_s1, cax=cbar_ax1)
    cbar1.set_label(r"$s_1$", fontsize=LABEL_SIZE)
    cbar1.ax.tick_params(labelsize=TICK_SIZE)

    cbar_ax2 = fig.add_axes([0.92, 0.1, 0.02, 0.35])
    cbar2 = fig.colorbar(im_tau, cax=cbar_ax2)
    cbar2.set_label(r"$\tau$", fontsize=LABEL_SIZE)
    cbar2.ax.tick_params(labelsize=TICK_SIZE)

    for i, ax in enumerate(axs.flat):
        _label_panel(ax, start_letter + i, fontsize=TITLE_SIZE)

    scale_suffix = "_logscale" if use_log_scale_convergence else "_linearscale"
    filename = (
        f"combined_heatmaps_largest_component_{network_type}"
        f"_homo{homo_val_heatmap}{scale_suffix}.pdf"
    )
    plt.savefig(os.path.join(out_dir, filename), dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}")
    return filename
