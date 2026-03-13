import matplotlib.pyplot as plt

plt.style.use(["science", "notebook"])

optimizers = ["COBYLA", "SLSQP", "NFT"]

colors = {
    "COBYLA": "#e74c3c",
    "SLSQP": "#9b59b6",
    "NFT": "#3498db",
}

hw_styles = {
    "Ion Trap": {"ls": "--", "marker": "s"},
    "Superconducting": {"ls": "-", "marker": "o"},
}


def extract_raw_zne(data, optimizer="COBYLA"):
    return data[optimizer]["hist"][-1], data[optimizer]["zne"]


def build_bar_data(ion_data, sc_data, optimizer="COBYLA"):
    ion_raw, ion_zne = extract_raw_zne(ion_data, optimizer)
    sc_raw, sc_zne = extract_raw_zne(sc_data, optimizer)

    labels = ["Ion Raw", "Ion ZNE", "SC Raw", "SC ZNE"]
    values = [ion_raw, ion_zne, sc_raw, sc_zne]

    return labels, values


def plot_vqe_convergence(history_data, ideal_hist, fci_energy, hardware_label):

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.plot(
        ideal_hist,
        color="black",
        lw=3,
        label="Noise-Free Baseline",
    )

    style = hw_styles.get(hardware_label, {"ls": "-", "marker": None})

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

    ax.axhline(
        fci_energy,
        color="red",
        linestyle=":",
        lw=2,
        label="Exact FCI",
    )

    ax.set_title(f"VQE Convergence – {hardware_label}", fontsize=16)
    ax.set_xlabel("Total Quantum Evaluations", fontsize=13)
    ax.set_ylabel("Energy (Ha)", fontsize=13)

    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_residual_error(ion_data, sc_data, fci_energy, optimizer="COBYLA"):

    labels, energies = build_bar_data(ion_data, sc_data, optimizer)

    errors = [abs(E - fci_energy) for E in energies]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(labels, errors, linewidth=1.3)

    ax.set_ylabel(r"$|E_{VQE}-E_{FCI}|$ (Ha)", fontsize=13)
    ax.set_title("Residual Error Comparison", fontsize=15)

    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_energy_expectations(ion_data, sc_data, fci_energy, optimizer="COBYLA"):

    labels, energies = build_bar_data(ion_data, sc_data, optimizer)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(labels, energies)

    ax.axhline(
        fci_energy,
        color="red",
        linestyle=":",
        lw=2,
        label="Exact FCI",
    )

    ax.set_ylabel("Energy (Ha)", fontsize=13)
    ax.set_title("Energy Expectations vs Exact", fontsize=15)

    ax.invert_yaxis()

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()
