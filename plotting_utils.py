from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.transpiler import CouplingMap
import matplotlib.colors as mcolors
import numpy as np
import scienceplots

optimizers = ["COBYLA", "BFGS", "Nelder-Mead", "SLSQP", "Powell", "TNC"]

start_color = "#2596be"
end_color = "#d80780"

cmap = mcolors.LinearSegmentedColormap.from_list(
    "optimizer_palette", [start_color, end_color]
)

colors = [mcolors.to_hex(cmap(i)) for i in np.linspace(0, 1, len(optimizers))]

OPTIMIZER_COLORS = dict(zip(optimizers, colors))

hardware_colors = {
    "superconducting": "#2596be",
    "ion_trap": "#d80780",
}

hardware_facecolors = {
    "superconducting": "#2595be50",
    "ion_trap": "#d807815a",
}


def plot_vqe_convergence(
    results,
    exact_energy=None,
    nuclear_repulsion=0.0,
    title="VQE Convergence",
    figsize=(10, 6),
    log_scale=False,
    ylabel="Energy (Hartree)",
    colors=None,
):
    """Plot VQE convergence curves from a *results* dict.

    Parameters
    ----------
    results : dict
        Output of :func:`run_vqe_multi` – maps method name to a dict
        containing at least ``"estimator_log"``.
    exact_energy : float
        Reference energy (electronic).  A dashed red horizontal line is
        drawn at ``exact_energy + nuclear_repulsion``.
    title : str
        Plot title.
    ylabel : str
        Y-axis label (overridden when ``log_scale=True``).
    colors : dict | None
        ``{method: matplotlib_color}`` mapping.
        Falls back to :data:`OPTIMIZER_COLORS`.
    log_scale : bool
        If ``True``, plot ``|E - E_exact|`` on a log scale instead of
        the raw energy.
    nuclear_repulsion : float
        Constant added to every plotted energy value (useful for
        total-energy comparisons).
    figsize : tuple
        Matplotlib figure size.

    """

    ref = exact_energy

    with plt.style.context(["science", "notebook"]):

        fig, ax = plt.subplots(figsize=figsize)

        # handle single-run or multi-optimizer results
        if "estimator_log" in results:
            results = {"VQE": results}

        for method, data in results.items():

            log = [e + nuclear_repulsion for e in data["estimator_log"]]

            if log_scale and ref is not None:
                log = [abs(e - ref) for e in log]

            ax.plot(
                log,
                color=None if colors is None else colors.get(method),
                label=method,
                lw=2,
            )

        if not log_scale and ref is not None:
            ax.axhline(
                ref,
                color="red",
                linestyle="--",
                label="Exact Energy",
            )

        ax.set_xlabel("Optimizer Iteration")
        ax.set_ylabel(ylabel if not log_scale else "|E − E₀| (Hartree)")
        ax.set_title(title)

        if log_scale:
            ax.set_yscale("log")

        ax.legend(fontsize=14)
        plt.tight_layout()
        plt.show()


def plot_hardware_comparison(
    results, hardware_configs, molecule_name, method, noise_tag="ideal", markevery=5
):
    with plt.style.context(["science", "notebook"]):
        fig, ax = plt.subplots(figsize=(11, 7))

        for hardware_name in hardware_configs:
            energy_history = results[molecule_name][hardware_name][noise_tag][method][
                "estimator_log"
            ]
            hardware_label = results[molecule_name][hardware_name][noise_tag][method][
                "hardware_label"
            ]

            ax.plot(
                energy_history,
                color=hardware_colors[hardware_name],
                label=hardware_label,
                marker="o",
                markersize=6,
                markevery=markevery,
                lw=2,
            )

        ax.axhline(
            y=results[molecule_name]["superconducting"][noise_tag][method][
                "reference_energy"
            ],
            color="red",
            linestyle="--",
            label="Exact Energy",
        )

        ax.set_xlabel("Optimizer Iteration")
        ax.set_ylabel("Estimated Energy (Hartree)")
        ax.set_title(f"Hardware Comparison ({noise_tag}) - {molecule_name} - {method}")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


plt.style.use(["science", "notebook"])

optimizers = ["COBYLA", "SLSQP", "NFT"]

colors = {
    "COBYLA": "#e74c3c",
    "SLSQP": "#9b59b6",
    "NFT": "#3498db",
}

hw_styles = {
    "ion_trap": {"ls": "--", "marker": "s"},
    "superconducting": {"ls": "-", "marker": "o"},
}


def plot_vqe_convergence(history_data, ideal_hist, fci_energy, hardware_label):

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.plot(ideal_hist, color="black", lw=3, label="Noise-Free Baseline")

    style = (
        hw_styles["ion_trap"]
        if hardware_label == "Ion Trap"
        else hw_styles["superconducting"]
    )

    for opt in optimizers:

        if opt not in history_data:
            continue

        hist = history_data[opt]["hist"]
        zne = history_data[opt]["zne"]

        ax.plot(
            hist,
            color=colors[opt],
            lw=2.2,
            label=f"{opt} Raw",
            markersize=5,
            markevery=10,
            **style,
        )

        ax.scatter(
            len(hist) - 1,
            zne,
            marker="*",
            s=220,
            color=colors[opt],
            edgecolor="black",
            zorder=10,
        )

    ax.axhline(fci_energy, color="red", linestyle=":", lw=2, label="Exact FCI")

    ax.set_title(f"VQE Convergence – {hardware_label}", fontsize=16)
    ax.set_xlabel("Total Quantum Evaluations", fontsize=13)
    ax.set_ylabel("Energy (Ha)", fontsize=13)

    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_residual_error(ion_data, sc_data, fci_energy):

    labels = ["Ion Raw", "Ion ZNE", "SC Raw", "SC ZNE"]

    errors = [
        abs(ion_data["COBYLA"]["hist"][-1] - fci_energy),
        abs(ion_data["COBYLA"]["zne"] - fci_energy),
        abs(sc_data["COBYLA"]["hist"][-1] - fci_energy),
        abs(sc_data["COBYLA"]["zne"] - fci_energy),
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(labels, errors, linewidth=1.3)

    ax.set_ylabel(r"$|E_{VQE}-E_{FCI}|$ (Ha)", fontsize=13)
    ax.set_title("Residual Error Comparison", fontsize=15)

    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_energy_expectations(ion_data, sc_data, fci_energy):

    labels = ["Ion Raw", "Ion ZNE", "SC Raw", "SC ZNE"]

    energies = [
        ion_data["COBYLA"]["hist"][-1],
        ion_data["COBYLA"]["zne"],
        sc_data["COBYLA"]["hist"][-1],
        sc_data["COBYLA"]["zne"],
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(labels, energies)

    ax.axhline(fci_energy, color="red", linestyle=":", lw=2, label="Exact FCI")

    ax.set_ylabel("Energy (Ha)", fontsize=13)
    ax.set_title("Energy Expectations vs Exact", fontsize=15)

    ax.invert_yaxis()

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_energy_expectations(ion_data, sc_data, fci_energy):

    labels = ["Ion Raw", "Ion ZNE", "SC Raw", "SC ZNE"]

    energies = [
        ion_data["COBYLA"]["hist"][-1],
        ion_data["COBYLA"]["zne"],
        sc_data["COBYLA"]["hist"][-1],
        sc_data["COBYLA"]["zne"],
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(labels, energies)

    ax.axhline(fci_energy, color="red", linestyle=":", lw=2, label="Exact FCI")

    ax.set_ylabel("Energy (Ha)", fontsize=13)
    ax.set_title("Energy Expectations vs Exact", fontsize=15)

    ax.invert_yaxis()

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()
