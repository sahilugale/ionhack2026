from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.transpiler import CouplingMap
import matplotlib.colors as mcolors
import numpy as np

optimizers = [
    "COBYLA",
    "BFGS",
    "Nelder-Mead",
    "SLSQP",
    "Powell",
    "TNC",
    "NFT",
]

start_color = "#2596be"
end_color = "#d80780"

cmap = mcolors.LinearSegmentedColormap.from_list(
    "optimizer_palette",
    [start_color, end_color]
)

colors = [mcolors.to_hex(cmap(i)) for i in np.linspace(0, 1, len(optimizers))]

OPTIMIZER_COLORS = dict(zip(optimizers, colors))

hardware_colors = {
    "superconducting": "#2596be",
    "ion_trap": "#d80780",
}

hardware_facecolors ={
    "superconducting": "#2595be50",
    "ion_trap": "#d807815a",
}

def plot_vqe_convergence(
    results: dict,
    exact_energy: float,
    title: str = "VQE Optimization Trajectory",
    ylabel: str = "Estimated Energy",
    colors: dict | None = None,
    log_scale: bool = False,
    nuclear_repulsion: float = 0.0,
    figsize: tuple = (10, 6),
) -> None:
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
        If ``True``, plot ``|E − E_exact|`` on a log scale instead of
        the raw energy.
    nuclear_repulsion : float
        Constant added to every plotted energy value (useful for
        total-energy comparisons).
    figsize : tuple
        Matplotlib figure size.

    Examples
    --------
    >>> plot_vqe_convergence(results, exact_energy, title="My VQE Run")
    >>> plot_vqe_convergence(results, exact_energy, log_scale=True,
    ...                      nuclear_repulsion=nuclear_repulsion,
    ...                      ylabel="Total Energy (Ha)")
    """
    if colors is None:
        colors = OPTIMIZER_COLORS

    ref = exact_energy + nuclear_repulsion
    with plt.style.context(["science", "notebook"]):
        fig,ax = plt.figure(figsize=figsize)

        for method, data in results.items():
            log = [e + nuclear_repulsion for e in data["estimator_log"]]
            if log_scale:
                log = [abs(e - ref) for e in log]
            ax.plot(log, color=colors.get(method), label=method, lw=2)

        if not log_scale:
            ax.axhline(ref, color="red", linestyle="--", label="Exact Energy")

        ax.set_xlabel("Optimizer Iteration")
        ax.set_ylabel(ylabel if not log_scale else "|E − E₀| (Hartree)")
        ax.set_title(title)
        if log_scale:
            ax.set_yscale("log")
        ax.legend(fontsize = 14)
        #ax.grid()
        plt.show()
        
        
def plot_hardware_comparison(results, molecule_name, method, noise_tag="ideal", markevery=5):
    with plt.style.context(["science", "notebook"]):
        fig, ax = plt.subplots(figsize=(11, 7))

        for hardware_name in hardware_configs:
            energy_history = results[molecule_name][hardware_name][noise_tag][method]["estimator_log"]
            hardware_label = results[molecule_name][hardware_name][noise_tag][method]["hardware_label"]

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
            y=results[molecule_name]["superconducting"][noise_tag][method]["reference_energy"],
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
    


