from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
from qiskit.circuit import ParameterVector


# Default color palette used in optimizer convergence plots
OPTIMIZER_COLORS: dict[str, str] = {
    "COBYLA": "blue",
    "BFGS": "green",
    "Nelder-Mead": "cyan",
    "SLSQP": "orange",
    "Powell": "purple",
    "TNC": "magenta",
    "NFT": "red",
}


def exact_ground_energy(hamiltonian) -> float:
    """Return the exact ground-state energy of a SparsePauliOp Hamiltonian.

    Uses ``eigvalsh`` (Hermitian path) for numerical stability.

    Parameters
    ----------
    hamiltonian : SparsePauliOp
        The qubit Hamiltonian.

    Returns
    -------
    float
        Minimum eigenvalue (electronic ground-state energy).
    """
    return float(np.min(np.linalg.eigvalsh(hamiltonian.to_matrix())))


def build_molecule_hamiltonian_jw(
    atom: str = "H 0 0 0; H 0 0 0.735",
    basis: str = "sto3g",
    charge: int = 0,
    spin: int = 0,
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
) -> tuple:
    """Build the Jordan-Wigner Hamiltonian for an arbitrary molecule via PySCF.

    Optionally applies an active-space reduction before mapping.
    Prints the exact electronic and total ground-state energies.

    Parameters
    ----------
    atom : str
        Atomic coordinates in PySCF format, e.g.
        ``"H 0 0 0; H 0 0 0.735"`` or ``"Li 0 0 0; H 0 0 1.594"``.
    basis : str
        Gaussian basis set name (default: ``"sto3g"``).
    charge : int
        Molecular charge (default: 0).
    spin : int
        Spin multiplicity minus one (2S, default: 0 for singlet).
    active_electrons : int | None
        Number of active electrons for :class:`ActiveSpaceTransformer`.
        Both *active_electrons* and *active_orbitals* must be provided
        together to activate the reduction.
    active_orbitals : int | None
        Number of active spatial orbitals for the active-space reduction.

    Returns
    -------
    hamiltonian_jw : SparsePauliOp
        Jordan-Wigner mapped Hamiltonian (electronic part).
    nuclear_repulsion : float
        Nuclear repulsion constant to add for total energies.
    e_ground_elec : float
        Exact electronic ground-state energy.
    num_spatial_orbitals : int
        Number of spatial orbitals (after any active-space reduction),
        useful for constructing a compatible ansatz.
    num_particles : tuple[int, int]
        ``(n_alpha, n_beta)`` electron counts (after active-space reduction).
    """
    from qiskit_nature.units import DistanceUnit
    from qiskit_nature.second_q.drivers import PySCFDriver
    from qiskit_nature.second_q.mappers import JordanWignerMapper
    from qiskit_nature.second_q.transformers import ActiveSpaceTransformer

    driver = PySCFDriver(
        atom=atom,
        basis=basis,
        charge=charge,
        spin=spin,
        unit=DistanceUnit.ANGSTROM,
    )
    problem = driver.run()

    if active_electrons is not None and active_orbitals is not None:
        transformer = ActiveSpaceTransformer(active_electrons, active_orbitals)
        problem = transformer.transform(problem)

    hamiltonian_jw = JordanWignerMapper().map(problem.hamiltonian.second_q_op())
    nuclear_repulsion = problem.nuclear_repulsion_energy

    num_spatial_orbitals = problem.num_spatial_orbitals
    num_particles = problem.num_particles  # (n_alpha, n_beta)

    e_ground_elec = exact_ground_energy(hamiltonian_jw)
    print(f"Molecule:                            {atom}")
    print(f"Basis:                               {basis}")
    print(f"Qubits (JW mapping):                 {hamiltonian_jw.num_qubits}")
    print(f"Spatial orbitals:                    {num_spatial_orbitals}")
    print(f"Electrons (alpha, beta):             {num_particles}")
    print(f"Exact Electronic Ground Energy:      {e_ground_elec:.6f} Ha")
    print(
        f"Exact Total Ground State Energy:     {e_ground_elec + nuclear_repulsion:.6f} Ha"
    )

    return (
        hamiltonian_jw,
        nuclear_repulsion,
        e_ground_elec,
        num_spatial_orbitals,
        num_particles,
    )


def build_h2_hamiltonian_jw(
    bond_length: float = 0.735,
    basis: str = "sto3g",
) -> tuple:
    """Build the H2 Jordan-Wigner Hamiltonian from a PySCF calculation.

    Convenience wrapper around :func:`build_molecule_hamiltonian_jw` kept
    for backwards compatibility.  For other molecules use
    :func:`build_molecule_hamiltonian_jw` directly.

    Parameters
    ----------
    bond_length : float
        H-H bond length in Ångström (default: 0.735).
    basis : str
        Gaussian basis set name (default: ``"sto3g"``).

    Returns
    -------
    hamiltonian_jw : SparsePauliOp
    nuclear_repulsion : float
    e_ground_elec : float
    """
    hamiltonian_jw, nuclear_repulsion, e_ground_elec, _, _ = (
        build_molecule_hamiltonian_jw(
            atom=f"H 0 0 0; H 0 0 {bond_length}",
            basis=basis,
            charge=0,
            spin=0,
        )
    )
    return hamiltonian_jw, nuclear_repulsion, e_ground_elec


def make_cost_function(circuit, hamiltonian, estimator):
    """Return a ``(cost_fn, energy_history, theta_history)`` triple.

    The returned *cost_fn* accepts a flat parameter array and evaluates
    ``⟨circuit(params)|hamiltonian|circuit(params)⟩``.  When
    ``store_history`` is ``True`` (default) it appends to the shared
    history lists.

    Compatible with both ``StatevectorEstimator`` and ``BackendEstimatorV2``
    result shapes.

    Parameters
    ----------
    circuit : QuantumCircuit
        Parameterised ansatz circuit.
    hamiltonian : SparsePauliOp
        Observable to measure.
    estimator : BaseEstimatorV2
        Any Qiskit estimator primitive.

    Returns
    -------
    cost_fn : callable(params, store_history=True) -> float
    energy_history : list[float]
        Per-iteration energies (filled in-place by *cost_fn*).
    theta_history : list[np.ndarray]
        Per-iteration parameter vectors (filled in-place by *cost_fn*).
    """
    energy_history: list[float] = []
    theta_history: list[np.ndarray] = []

    def cost_fn(params, store_history: bool = True) -> float:
        pub = (circuit, hamiltonian, params)
        job = estimator.run([pub])
        # np.asarray(...).flat[0] handles both scalar (BackendEstimatorV2)
        # and 1-element array (StatevectorEstimator) result shapes.
        energy = float(np.asarray(job.result()[0].data.evs).flat[0])
        if store_history:
            energy_history.append(energy)
            theta_history.append(np.asarray(params).copy())
        return energy

    return cost_fn, energy_history, theta_history


def run_vqe_multi(
    circuit,
    hamiltonian,
    estimator,
    methods: list[str] | None = None,
    maxiter: int = 200,
    seed: int | None = None,
) -> dict:
    """Run VQE independently for each classical optimizer method.

    Parameters
    ----------
    circuit : QuantumCircuit
        Parameterised ansatz.
    hamiltonian : SparsePauliOp
        Observable.
    estimator : BaseEstimatorV2
        Qiskit estimator primitive.
    methods : list[str] | None
        Optimizer names accepted by :func:`scipy.optimize.minimize`.
        Defaults to ``["COBYLA", "BFGS", "Nelder-Mead"]``.
    maxiter : int
        Maximum iterations per optimizer.
    seed : int | None
        Random seed for reproducible initial parameters.

    Returns
    -------
    dict
        ``{ method_name: {'fun', 'x', 'theta_log', 'estimator_log'} }``
    """

    if methods is None:
        methods = ["COBYLA", "BFGS", "Nelder-Mead", "NFT"]

    rng = np.random.default_rng(seed)
    initial_params = rng.uniform(-np.pi, np.pi, circuit.num_parameters)

    results: dict = {}
    for m in methods:
        cost_fn, energy_history, theta_history = make_cost_function(
            circuit, hamiltonian, estimator
        )
        res = minimize(cost_fn, initial_params, method=m, options={"maxiter": maxiter})
        results[m] = {
            "fun": res.fun,
            "x": res.x,
            "theta_log": theta_history,
            "estimator_log": energy_history,
        }
        print(f"Method: {m}, Optimal value: {res.fun:.6f}, Optimal parameters: {res.x}")

    return results


def transpile_for_ions(
    circuit,
    basis_gates: list[str] | None = None,
    optimization_level: int = 3,
) -> tuple:
    """Transpile *circuit* to a fully-connected ion-trap topology.

    Parameters
    ----------
    circuit : QuantumCircuit
        Circuit to transpile.
    basis_gates : list[str] | None
        Native gate set.  Defaults to ``["rx", "ry", "rz", "rxx"]``.
    optimization_level : int
        Qiskit transpiler optimisation level (0-3).

    Returns
    -------
    transpiled_circuit : QuantumCircuit
    coupling_map : CouplingMap
        The all-to-all coupling map used during transpilation.
    """
    if basis_gates is None:
        basis_gates = ["rx", "ry", "rz", "rxx"]

    coupling_map = CouplingMap.from_full(circuit.num_qubits)
    transpiled = transpile(
        circuit,
        basis_gates=basis_gates,
        coupling_map=coupling_map,
        optimization_level=optimization_level,
    )
    return transpiled, coupling_map


def build_uccsd_ansatz(
    num_spatial_orbitals: int,
    num_particles: tuple[int, int] = (1, 1),
):
    """Build a UCCSD ansatz with HartreeFock initial state via ParityMapper.

    Parameters
    ----------
    num_spatial_orbitals : int
        Number of spatial orbitals in the active space.
    num_particles : tuple[int, int]
        (n_alpha, n_beta) electron counts.

    Returns
    -------
    UCCSD
        Parameterised UCCSD circuit ready for VQE.
    """
    from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
    from qiskit_nature.second_q.mappers import ParityMapper

    mapper = ParityMapper(num_particles=num_particles)
    initial_state = HartreeFock(
        num_spatial_orbitals=num_spatial_orbitals,
        num_particles=num_particles,
        qubit_mapper=mapper,
    )
    return UCCSD(
        num_spatial_orbitals=num_spatial_orbitals,
        num_particles=num_particles,
        qubit_mapper=mapper,
        initial_state=initial_state,
    )


def build_ucc_ansatz(
    num_spatial_orbitals: int,
    num_particles: tuple[int, int] = (1, 1),
):
    """Build a UCC ansatz with HartreeFock initial state via ParityMapper.

    Parameters
    ----------
    num_spatial_orbitals : int
        Number of spatial orbitals in the active space.
    num_particles : tuple[int, int]
        (n_alpha, n_beta) electron counts.

    Returns
    -------
    UCC
        Parameterised UCC circuit ready for VQE.
    """
    from qiskit_nature.second_q.circuit.library import HartreeFock, UCC
    from qiskit_nature.second_q.mappers import ParityMapper

    mapper = ParityMapper(num_particles=num_particles)
    initial_state = HartreeFock(
        num_spatial_orbitals=num_spatial_orbitals,
        num_particles=num_particles,
        qubit_mapper=mapper,
    )
    return UCC(
        num_spatial_orbitals=num_spatial_orbitals,
        num_particles=num_particles,
        qubit_mapper=mapper,
        initial_state=initial_state,
    )


def build_ry_cnot_ansatz(n_qubits: int, layers: int = 1):
    """Hardware-efficient RY + circular-CNOT ansatz.

    Structure: ``RY(θ)`` on every qubit repeated for *layers*, followed by
    a single circular CNOT chain ``0→1→…→(n-1)→0``.  This is the ansatz
    used in several papers and reproduced across multiple notebooks.

    Parameters
    ----------
    n_qubits : int
        Number of qubits.
    layers : int
        Number of RY rotation layers (each layer adds ``n_qubits`` params).

    Returns
    -------
    QuantumCircuit
        Parameterised circuit with ``n_qubits * layers`` parameters.
    """
    from qiskit.circuit import QuantumCircuit, ParameterVector

    qc = QuantumCircuit(n_qubits)
    theta = ParameterVector("θ", n_qubits * layers)

    for layer in range(layers):
        for q in range(n_qubits):
            qc.ry(theta[layer * n_qubits + q], q)

    for q in range(n_qubits - 1):
        qc.cx(q, q + 1)
    qc.cx(n_qubits - 1, 0)

    return qc


def build_heuristic_ansatz(qubits, layers):
    qc = QuantumCircuit(qubits)
    thetas = ParameterVector("theta", qubits * layers)

    for i in range(layers):
        for j in range(qubits):
            qc.ry(thetas[i * qubits + j], j)

    for i in range(qubits - 1):
        qc.cx(i, i + 1)

    qc.cx(qubits - 1, 0)
    return qc


def hardware_efficient_ansatz(qubits, reps=1, entangle_angle=np.pi / 2):
    qc = QuantumCircuit(qubits)

    # Now we only need parameters for the rotation layers (RY, RZ)
    num_params = qubits * 2 * (reps + 1)
    theta = ParameterVector("θ", length=num_params)

    idx = 0
    # Initial Rotation Layer
    for q in range(qubits):
        qc.ry(theta[idx], q)
        qc.rz(theta[idx + 1], q)
        idx += 2

    for _ in range(reps):
        # FIXED All-to-all RXX entanglement
        for i in range(qubits):
            for j in range(i + 1, qubits):
                qc.rxx(entangle_angle, i, j)  # No parameter here

        # Subsequent Rotation Layer
        for q in range(qubits):
            qc.ry(theta[idx], q)
            qc.rz(theta[idx + 1], q)
            idx += 2

    return qc


def build_ion_trap_noise_model(
    p_single: float = 3e-4,
    p_double: float = 1e-2,
):
    """Depolarising noise model representative of an ion-trap device.

    Applies identical single-qubit depolarising errors to ``rx``, ``ry``,
    ``rz`` and a two-qubit depolarising error to the native ``rxx`` gate.

    Parameters
    ----------
    p_single : float
        Depolarising probability for single-qubit gates (default: 3e-4).
    p_double : float
        Depolarising probability for the ``rxx`` gate (default: 1e-2).

    Returns
    -------
    qiskit_aer.noise.NoiseModel
    """
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p_single, 1), ["rx", "ry", "rz"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p_double, 2), ["rxx"])
    return nm
