import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# =============================================================================
# 1. DATA ACQUISITION
# =============================================================================
def load_vqe_payload(filepath="data/H2/HEA_H2_analytics.json"):
    file_path = Path(filepath)
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: Scientific payload {file_path} not found.")
        return None

data = load_vqe_payload()
if not data: exit()

fci_energy = data["fci_energy"]
ideal_hist = data["ideal_history"]
ion_data = data["ion_data"]
sc_data = data["sc_data"]
depths = data["depths"]
molecule = data.get("molecule", "H2").replace("H2", "$H_2$").replace("LIH", "LiH")

optimizers = ["COBYLA", "SLSQP", "NFT"]
colors = {'COBYLA': '#e74c3c', 'SLSQP': '#9b59b6', 'NFT': '#3498db'}

# =============================================================================
# PLOT 1 & 2: CONVERGENCE DYNAMICS (Ion Trap & Superconducting)
# =============================================================================
def plot_convergence(hw_payload, title_name):
    plt.figure(figsize=(12, 7))
    plt.plot(ideal_hist, color='black', label="Theoretical Baseline (Noiseless)", linewidth=3, zorder=10)
    
    for opt in optimizers:
        if opt not in hw_payload: continue
        hist, zne = hw_payload[opt]['hist'], hw_payload[opt]['zne']
        plt.plot(hist, label=f"{opt} (Raw)", color=colors[opt], alpha=0.7, linewidth=2)
        plt.scatter(len(hist)-1, zne, color=colors[opt], marker='*', s=350, edgecolor='black', zorder=15)
        plt.vlines(x=len(hist)-1, ymin=min(zne, hist[-1]), ymax=max(zne, hist[-1]), color=colors[opt], linestyle=':', alpha=0.8)

    plt.axhline(y=fci_energy, color='gray', linestyle='--', linewidth=2, label='FCI Limit (Exact)')
    plt.title(f"VQE Convergence Dynamics: {molecule} {title_name}", fontsize=15, fontweight='bold')
    plt.xlabel("Optimization Iterations", fontsize=12)
    plt.ylabel("Electronic Energy ($E_h$)", fontsize=12)
    plt.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)
    plt.grid(True, alpha=0.15)
    plt.tight_layout()
    plt.show()

# =============================================================================
# PLOT 3: ABSOLUTE RESIDUAL ERROR (NFT Optimized)
# =============================================================================
def plot_error_analysis(target_opt='NFT'):
    plt.figure(figsize=(10, 6))
    labels = ['Ion Trap\nRaw', 'Ion Trap\nZNE', 'SC\nRaw', 'SC\nZNE']
    
    # Ensuring fallback if NFT was not selected
    opt_key = target_opt if target_opt in ion_data else 'COBYLA'
    
    errors = [
        abs(ion_data[opt_key]['hist'][-1] - fci_energy), abs(ion_data[opt_key]['zne'] - fci_energy if 'fci_energy' in locals() else fci_energy),
        abs(sc_data[opt_key]['hist'][-1] - fci_energy), abs(sc_data[opt_key]['zne'] - fci_energy)
    ]

    bars = plt.bar(labels, errors, color='#c0392b', edgecolor='black', linewidth=1.5)
    plt.axhline(y=0.0, color='black', linewidth=1.5)
    plt.ylabel(r"Residual Error $|E_{VQE} - E_{FCI}|$ ($E_h$)", fontsize=12)
    plt.title(f"Absolute Residual Error: {molecule} ({opt_key} Optimized)", fontsize=14, fontweight='bold')
    
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width()/2.0, bar.get_height() + (max(errors)*0.02), f"{bar.get_height():.4f}", ha='center', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.show()

# =============================================================================
# PLOT 4: INSTRUCTION DEPTH COMPARISON
# =============================================================================
def plot_depth_overhead():
    plt.figure(figsize=(9, 6))
    depth_labels = ['Ion Trap\n(Full Connectivity)', 'Superconducting\n(Linear Topology)']
    depth_vals = [depths["Ion"], depths["SC"]]
    
    bars = plt.bar(depth_labels, depth_vals, color=['#8e44ad', '#f39c12'], edgecolor='black', linewidth=1.5)
    plt.ylabel("Transpiled Gate Depth ($N_{gates}$)", fontsize=12)
    plt.title(f"Topological Mapping Overhead: {molecule}", fontsize=14, fontweight='bold')
    
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width()/2.0, bar.get_height() + (max(depth_vals)*0.02), f"{int(bar.get_height())}", ha='center', fontweight='bold', fontsize=12)
    
    plt.grid(axis='y', alpha=0.2, linestyle='--')
    plt.tight_layout()
    plt.show()

# Run commands
if __name__ == "__main__":
    plot_convergence(ion_data, "Ion Trap Architecture")
    plot_convergence(sc_data, "Superconducting Topology")
    plot_error_analysis()
    plot_depth_overhead()