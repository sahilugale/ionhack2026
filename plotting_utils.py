from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.transpiler import CouplingMap

# Default color palette used in optimizer convergence plots
OPTIMIZER_COLORS: dict[str, str] = {
    "COBYLA": "blue",
    "BFGS": "green",
    "Nelder-Mead": "cyan",
    "SLSQP": "orange",
    "Powell": "purple",
    "TNC": "magenta",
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
    plt.figure(figsize=figsize)

    for method, data in results.items():
        log = [e + nuclear_repulsion for e in data["estimator_log"]]
        if log_scale:
            log = [abs(e - ref) for e in log]
        plt.plot(log, color=colors.get(method), label=method, lw=2)

    if not log_scale:
        plt.axhline(ref, color="red", linestyle="--", label="Exact Energy")

    plt.xlabel("Optimizer Iteration")
    plt.ylabel(ylabel if not log_scale else "|E − E₀| (Hartree)")
    plt.title(title)
    if log_scale:
        plt.yscale("log")
    plt.legend()
    plt.grid()
    plt.show()
