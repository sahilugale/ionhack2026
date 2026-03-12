from __future__ import annotations
import numpy as np
import json
from pathlib import Path
from typing import Literal

from scipy.optimize import minimize

from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit.primitives import BackendEstimatorV2
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.circuit.library import UCCSD, UCC, HartreeFock

from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from qiskit_algorithms.optimizers import SLSQP, NFT

from mitiq.zne import execute_with_zne
from mitiq.zne.scaling import fold_gates_at_random
from mitiq.zne.inference import LinearFactory


hardwareType = Literal["ion_trap", "superconducting"]
optimizerType = Literal["COBYLA", "SLSQP", "NFT"]
ansatzType = Literal["UCCSD", "UCC", "HEA_TI"]


def build_molecule(
    atom="H 0 0 0; H 0 0 0.735",
    basis="sto3g",
):
    """
    Build qubit Hamiltonian and molecular problem using PySCF + JW mapping.
    """

    driver = PySCFDriver(atom=atom, basis=basis)
    problem = driver.run()

    mapper = JordanWignerMapper()
    qubit_op = mapper.map(problem.hamiltonian.second_q_op())

    nuclear_shift = problem.nuclear_repulsion_energy

    return problem, qubit_op, mapper, nuclear_shift


def build_ansatz(problem, mapper, ansatz_type: ansatzType):

    initial_state = HartreeFock(
        problem.num_spatial_orbitals, problem.num_particles, mapper
    )

    if ansatz_type == "UCCSD":

        ansatz = UCCSD(
            problem.num_spatial_orbitals,
            problem.num_particles,
            mapper,
            initial_state=initial_state,
        )

    elif ansatz_type == "UCC":

        ansatz = UCC(
            problem.num_spatial_orbitals,
            problem.num_particles,
            mapper,
            initial_state=initial_state,
        )

    elif ansatz_type == "HEA_TI":

        from qiskit.circuit import QuantumCircuit, ParameterVector

        n_qubits = problem.num_spatial_orbitals * 2
        qc = QuantumCircuit(n_qubits)

        params = ParameterVector("θ", length=n_qubits * 3)

        idx = 0
        for q in range(n_qubits):
            qc.rx(params[idx], q)
            qc.ry(params[idx + 1], q)
            qc.rz(params[idx + 2], q)
            idx += 3

        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                qc.rxx(np.pi / 2, i, j)

        ansatz = qc

    else:
        raise ValueError(ansatz_type)

    return ansatz


def build_hardware_backend(
    hardware: hardwareType, p1q_error=0.001, p2q_error=0.03, shots=8192
):

    noise_model = NoiseModel()

    if hardware == "ion_trap":

        coupling = CouplingMap.from_full(4)
        basis = ["rx", "ry", "rz", "rxx"]

        noise_model.add_all_qubit_quantum_error(
            depolarizing_error(p1q_error, 1), ["rx", "ry", "rz"]
        )

        noise_model.add_all_qubit_quantum_error(
            depolarizing_error(p2q_error, 2), ["rxx"]
        )

    elif hardware == "superconducting":

        coupling = FakeManilaV2().coupling_map
        basis = ["sx", "rz", "cx"]

        noise_model.add_all_qubit_quantum_error(
            depolarizing_error(p1q_error, 1), ["sx", "rz"]
        )

        noise_model.add_all_qubit_quantum_error(
            depolarizing_error(p2q_error, 2), ["cx"]
        )

    else:
        raise ValueError(hardware)

    backend = AerSimulator(noise_model=noise_model, shots=shots)

    estimator = BackendEstimatorV2(backend=backend)

    return estimator, coupling, basis


def transpile_for_hardware(ansatz, observable, coupling, basis):

    pm = generate_preset_pass_manager(
        optimization_level=3, basis_gates=basis, coupling_map=coupling
    )

    transpiled_ansatz = pm.run(ansatz)
    transpiled_obs = observable.apply_layout(transpiled_ansatz.layout)

    return transpiled_ansatz, transpiled_obs


# ============================================================
# 5. Optimizer Factory
# ============================================================


def get_optimizer(name: optimizerType, maxiter=40):

    if name == "COBYLA":

        return lambda fn, x0: minimize(
            fn, x0=x0, method="COBYLA", options={"maxiter": maxiter}
        )

    elif name == "SLSQP":

        return lambda fn, x0: SLSQP(maxiter=maxiter).minimize(fn, x0)

    elif name == "NFT":

        return lambda fn, x0: NFT(maxiter=maxiter).minimize(fn, x0)

    else:
        raise ValueError(name)


# ============================================================
# 6. VQE Engine
# ============================================================


def run_vqe(
    estimator,
    ansatz,
    observable,
    nuclear_shift,
    initial_point,
    optimizer_name: optimizerType,
):

    history = []

    def cost_fn(params):

        pub = (ansatz.assign_parameters(params), observable)

        res = estimator.run([pub]).result()[0]

        energy = float(np.atleast_1d(res.data.evs)[0]) + nuclear_shift

        history.append(energy)

        return energy

    optimizer = get_optimizer(optimizer_name)

    result = optimizer(cost_fn, initial_point)

    return result, history


# ============================================================
# 7. Zero Noise Extrapolation
# ============================================================


def apply_zne(estimator, circuit, observable, nuclear_shift):

    def mitiq_executor(circ):

        pub = (circ, observable)

        res = estimator.run([pub]).result()[0]

        return float(np.atleast_1d(res.data.evs)[0])

    mitigated = execute_with_zne(
        circuit=circuit,
        executor=mitiq_executor,
        factory=LinearFactory(scale_factors=[1.0, 1.5, 2.0]),
        scale_noise=fold_gates_at_random,
    )

    return mitigated + nuclear_shift


# ============================================================
# 8. Experiment Pipeline
# ============================================================


def run_experiment(
    molecule="H2",
    ansatz_type: ansatzType = "UCCSD",
    optimizers=("COBYLA", "SLSQP", "NFT"),
):

    problem, qubit_op, mapper, nuclear_shift = build_molecule()

    ansatz = build_ansatz(problem, mapper, ansatz_type)

    np.random.seed(42)
    initial_point = np.random.uniform(-np.pi, np.pi, ansatz.num_parameters)

    results = {"SC": {}, "Ion": {}}

    for hardware in ["ion_trap", "superconducting"]:

        estimator, coupling, basis = build_hardware_backend(hardware)

        t_ansatz, t_obs = transpile_for_hardware(ansatz, qubit_op, coupling, basis)

        for opt in optimizers:

            print(f"Running {hardware} with {opt}")

            res, hist = run_vqe(
                estimator, t_ansatz, t_obs, nuclear_shift, initial_point, opt
            )

            mitigated = apply_zne(
                estimator, t_ansatz.assign_parameters(res.x), t_obs, nuclear_shift
            )

            key = "Ion" if hardware == "ion_trap" else "SC"

            results[key][opt] = {"hist": hist, "zne": mitigated}

    return results


# ============================================================
# 9. Data Export
# ============================================================


def export_results(results, molecule="H2", ansatz="UCCSD"):

    folder = Path(f"data/{molecule}")
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / f"{ansatz}_{molecule}_analytics.json"

    with open(path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Saved results to {path}")


# ============================================================
# 10. Main
# ============================================================

if __name__ == "__main__":

    results = run_experiment()

    export_results(results)
