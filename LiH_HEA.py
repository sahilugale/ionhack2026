import numpy as np
import json
from pathlib import Path
from scipy.optimize import minimize

from qiskit import transpile, QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit.primitives import BackendEstimatorV2
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_nature.second_q.mappers import ParityMapper

from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from qiskit_algorithms.optimizers import SLSQP, NFT

from mitiq.zne import execute_with_zne
from mitiq.zne.scaling import fold_gates_at_random
from mitiq.zne.inference import LinearFactory

# ==========================================
# 1. CHEMISTRY SETUP: LiH with Active Space
# ==========================================
molecule_name = "LiH"
driver = PySCFDriver(atom="Li 0 0 0; H 0 0 1.5", basis="sto3g")
problem = driver.run()

# High-fidelity reduction: Focus on 2 electrons in 3 spatial orbitals
transformer = ActiveSpaceTransformer(num_electrons=2, num_spatial_orbitals=3)
reduced_problem = transformer.transform(problem)

# Mapping to Qubits using ParityMapper
mapper = ParityMapper(num_particles=reduced_problem.num_particles)
qubit_op = mapper.map(reduced_problem.second_q_ops()[0])
nuclear_shift = sum(reduced_problem.hamiltonian.constants.values())
fci_energy = -7.8633 
num_qubits = qubit_op.num_qubits

# ==========================================
# THE CHANGE: Custom Ring-Entangled HEA
# ==========================================
def custom_hea_ansatz(qubits, layers):
    qc = QuantumCircuit(qubits)
    # Total parameters: qubits * layers
    thetas = ParameterVector('theta', qubits * layers)

    for i in range(layers):
        # Rotation Layer
        for j in range(qubits):
            qc.ry(thetas[i * qubits + j], j)

        # Entanglement Layer (Ring topology)
        for j in range(qubits - 1):
            qc.cx(j, j + 1)
        if qubits > 1:
            qc.cx(qubits - 1, 0)
            
    return qc

# Generating the ansatz with 2 layers for a balanced depth
ansatz = custom_hea_ansatz(num_qubits, layers=2)

np.random.seed(42)
initial_point = np.random.uniform(-np.pi, np.pi, ansatz.num_parameters)

# ==========================================
# 2. HARDWARE TOPOLOGIES (3% Noise)
# ==========================================
p1q_error = 0.001 
p2q_error = 0.03  

# --- Ion Trap ---
ion_coupling = CouplingMap.from_full(num_qubits)
ion_basis = ['rx', 'ry', 'rz', 'rxx']
ion_pm = generate_preset_pass_manager(optimization_level=3, basis_gates=ion_basis, coupling_map=ion_coupling)
ion_ansatz = ion_pm.run(ansatz)
ion_obs = qubit_op.apply_layout(ion_ansatz.layout)

ion_nm = NoiseModel()
ion_nm.add_all_qubit_quantum_error(depolarizing_error(p1q_error, 1), ['rx', 'ry', 'rz'])
ion_nm.add_all_qubit_quantum_error(depolarizing_error(p2q_error, 2), ['rxx'])
ion_est = BackendEstimatorV2(backend=AerSimulator(noise_model=ion_nm, shots=8192))

# --- Superconducting ---
sc_coupling = FakeManilaV2().coupling_map 
sc_basis = ['sx', 'rz', 'cx']
sc_pm = generate_preset_pass_manager(optimization_level=3, basis_gates=sc_basis, coupling_map=sc_coupling)
sc_ansatz = sc_pm.run(ansatz)
sc_obs = qubit_op.apply_layout(sc_ansatz.layout)

sc_nm = NoiseModel()
sc_nm.add_all_qubit_quantum_error(depolarizing_error(p1q_error, 1), ['sx', 'rz'])
sc_nm.add_all_qubit_quantum_error(depolarizing_error(p2q_error, 2), ['cx'])
sc_est = BackendEstimatorV2(backend=AerSimulator(noise_model=sc_nm, shots=8192))

ideal_est = BackendEstimatorV2(backend=AerSimulator(shots=8192))

# ==========================================
# 3. EXECUTION ENGINE
# ==========================================
def run_vqe(estimator, transpiled_ansatz, transpiled_obs, optimizer_name):
    history = []
    def cost_fn(params):
        pub = (transpiled_ansatz.assign_parameters(params), transpiled_obs)
        res = estimator.run([pub]).result()[0]
        energy = float(np.atleast_1d(res.data.evs)[0]) + nuclear_shift
        history.append(energy)
        return energy

    max_iters = 50 
    
    if optimizer_name == 'COBYLA':
        res = minimize(cost_fn, x0=initial_point, method='COBYLA', options={'maxiter': max_iters})
    elif optimizer_name == 'SLSQP':
        slsqp = SLSQP(maxiter=max_iters)
        res = slsqp.minimize(fun=cost_fn, x0=initial_point)
    elif optimizer_name == 'NFT':
        nft = NFT(maxiter=max_iters)
        res = nft.minimize(fun=cost_fn, x0=initial_point)
        
    def mitiq_executor(circuit):
        pub = (circuit, transpiled_obs)
        return float(np.atleast_1d(estimator.run([pub]).result()[0].data.evs)[0])

    optimal_circ = transpiled_ansatz.assign_parameters(res.x)
    mitigated_ev = execute_with_zne(
        circuit=optimal_circ, executor=mitiq_executor,
        factory=LinearFactory(scale_factors=[1.0, 1.5, 2.0]), scale_noise=fold_gates_at_random
    )
    
    return history, (mitigated_ev + nuclear_shift)

# ==========================================
# 4. RUN & PERSIST DATA
# ==========================================
optimizers = ['COBYLA', 'SLSQP', 'NFT']
results = {'SC': {}, 'Ion': {}}

print("Computing Ideal Baseline for Custom HEA...")
ideal_hist, _ = run_vqe(ideal_est, ion_ansatz, ion_obs, 'COBYLA')

for opt in optimizers:
    print(f"Executing Ion Trap ({opt})...")
    hist, zne = run_vqe(ion_est, ion_ansatz, ion_obs, opt)
    results['Ion'][opt] = {'hist': hist, 'zne': zne}
    
    print(f"Executing Superconducting ({opt})...")
    hist, zne = run_vqe(sc_est, sc_ansatz, sc_obs, opt)
    results['SC'][opt] = {'hist': hist, 'zne': zne}

folder_path = Path(f"data/{molecule_name}")
folder_path.mkdir(parents=True, exist_ok=True)

export_data = {
    "fci_energy": fci_energy,
    "ideal_history": ideal_hist,
    "sc_data": results['SC'],
    "ion_data": results['Ion'],
    "depths": {"Ion": ion_ansatz.depth(), "SC": sc_ansatz.depth()}
}

file_path = folder_path / "LiH_ActiveSpace_Custom_HEA_Analytics.json"
with open(file_path, 'w') as f:
    json.dump(export_data, f, indent=4)
print(f"\nCustom HEA Data securely written to {file_path}")