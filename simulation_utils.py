from __future__ import annotations
from typing_extensions import Literal
from qiskit.circuit import ParameterVector

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
import matplotlib.colors as mcolors
import numpy as np

moleculeName = Literal["H2", "LiH"]

hardwareName = Literal["superconducting", "ion_trap"]

optimizers_literal = Literal[
    "COBYLA",
    "BFGS",
    "Nelder-Mead",
    "SLSQP",
    "Powell",
    "TNC",
    "NFT",
]

optimizers = [
    "COBYLA",
    "BFGS",
    "Nelder-Mead",
    "SLSQP",
    "Powell",
    "TNC",
    "NFT",
]

ansatzType = Literal["ry_cnot", "uccsd", "ucc", "heuristic", "hardware_efficient"]

start_color = "#2596be"
end_color = "#d80780"

cmap = mcolors.LinearSegmentedColormap.from_list(
    "optimizer_palette", [start_color, end_color]
)

colors = [mcolors.to_hex(cmap(i)) for i in np.linspace(0, 1, len(optimizers))]

OPTIMIZER_COLORS = dict(zip(optimizers, colors))

hydrogen_config = {
    "name": "H2",
    "atom": "H 0 0 0; H 0 0 0.735",
    "basis": "sto3g",
    "reference_energy": -1.136189454088,
    "charge": 0,
    "spin": 0,
    "active_electrons": 2,
    "active_orbitals": 2,
}
lih_config = {
    "name": "LiH",
    "atom": "Li 0 0 0; H 0 0 1.5",
    "basis": "sto3g",
    "reference_energy": -7.8415,
    "charge": 0,
    "spin": 0,
    "active_electrons": 2,
    "active_orbitals": 2,
}

molecule_configs = {
    "name": str,
    "atom": str,
    "basis": str,
    "reference_energy": float,
    "charge": int | None,
    "spin": int | None,
    "active_electrons": int | None,
    "active_orbitals": int | None,
}

hardware_configs = {
    "superconducting": {
        "label": "Superconducting (CX, linear NN)",
        "basis_gates": ["rz", "sx", "x", "cx"],
        "coupling_type": "line",
    },
    "ion_trap": {
        "label": "Ion trap (RXX, all-to-all)",
        "basis_gates": ["rx", "rz", "rxx"],
        "coupling_type": "full",
    },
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
    classical_shift = sum(problem.hamiltonian.constants.values())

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
    print(f"classical shift (Hamiltonian constant terms): {classical_shift:.6f} Ha")

    return (
        hamiltonian_jw,
        nuclear_repulsion,
        e_ground_elec,
        num_spatial_orbitals,
        num_particles,
        classical_shift,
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
    hamiltonian_jw, nuclear_repulsion, e_ground_elec, _, _, _ = (
        build_molecule_hamiltonian_jw(
            atom=f"H 0 0 0; H 0 0 {bond_length}",
            basis=basis,
            charge=0,
            spin=0,
        )
    )
    return hamiltonian_jw, nuclear_repulsion, e_ground_elec


def make_cost_function(circuit, hamiltonian, estimator, nuclear_repulsion,classical_shift):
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
        energy = float(np.asarray(job.result()[0].data.evs).flat[0]) + classical_shift
        if store_history:
            energy_history.append(energy)
            theta_history.append(np.asarray(params).copy())
        return energy

    return cost_fn, energy_history, theta_history


def get_coupling_map(n_qubits, coupling_type):
    if coupling_type == "line":
        return CouplingMap.from_line(n_qubits)
    elif coupling_type == "full":
        return CouplingMap.from_full(n_qubits)
    else:
        raise ValueError(f"Unknown coupling type: {coupling_type}")


def build_noise_model(hardware_name, p_single=2e-4, p_double=1e-2):
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    noise_model = NoiseModel()

    error_single = depolarizing_error(p_single, 1)
    error_double = depolarizing_error(p_double, 2)

    if hardware_name == "ion_trap":
        noise_model.add_all_qubit_quantum_error(error_single, ["rx", "ry", "rz"])
        noise_model.add_all_qubit_quantum_error(error_double, ["rxx"])

    elif hardware_name == "superconducting":
        noise_model.add_all_qubit_quantum_error(error_single, ["rz", "sx", "x"])
        noise_model.add_all_qubit_quantum_error(error_double, ["cx"])

    else:
        raise ValueError(f"Unknown hardware: {hardware_name}")

    return noise_model


def build_estimator(
    hardware_name,
    use_noise=False,
    p_single=3e-4,
    p_double=1e-2,
    shots=4096,
    seed=7,
):

    from qiskit.primitives import StatevectorEstimator, BackendEstimatorV2
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    if not use_noise:
        return StatevectorEstimator(), None

    noise_model = build_noise_model(
        hardware_name=hardware_name,
        p_single=p_single,
        p_double=p_double,
    )

    backend = AerSimulator(
        noise_model=noise_model,
        shots=shots,
        seed_simulator=seed,
    )

    estimator = BackendEstimatorV2(
        backend=backend,
        options={"seed_simulator": seed},
    )

    return estimator, noise_model


def run_vqe(
    molecule_config: dict,
    method: optimizers_literal,
    nuclear_repulsion: float,
    hardware_name: hardwareName,
    ansatz_type: ansatzType,
    layers: int = 2,
    maxiter: int = 150,
    seed: int = 7,
    use_noise: bool = False,
    p_single: float = 3e-4,
    p_double: float = 1e-2,
    shots: int = 4096,
):
    hardware_cfg = hardware_configs[hardware_name]

    hamiltonian, _, _, _, _, classical_shift = build_molecule_hamiltonian_jw(
        atom=molecule_config["atom"],
        basis=molecule_config["basis"],
        charge=molecule_config.get("charge", 0),
        spin=molecule_config.get("spin", 0),
        active_electrons=molecule_config.get("active_electrons"),
        active_orbitals=molecule_config.get("active_orbitals"),
    )
    num_qubits = hamiltonian.num_qubits

    if ansatz_type == "ry_cnot":
        logical_ansatz = build_ry_cnot_ansatz(num_qubits, layers=layers)
    elif ansatz_type == "uccsd":
        logical_ansatz = build_uccsd_ansatz(
            num_spatial_orbitals=molecule_config["active_orbitals"],
            num_particles=(
                molecule_config["active_electrons"] // 2,
                molecule_config["active_electrons"] // 2,
            ),
        )
    elif ansatz_type == "ucc":

        logical_ansatz = build_ucc_ansatz(
            num_spatial_orbitals=molecule_config["active_orbitals"],
            num_particles=(
                molecule_config["active_electrons"] // 2,
                molecule_config["active_electrons"] // 2,
            ),
        )
    elif ansatz_type == "heuristic":
        logical_ansatz = build_heuristic_ansatz(num_qubits, layers=layers)
    elif ansatz_type == "hardware_efficient":
        logical_ansatz = hardware_efficient_ansatz(num_qubits)
    else:
        raise ValueError(f"Unknown ansatz_type: {ansatz_type}")

    coupling_map = get_coupling_map(num_qubits, hardware_cfg["coupling_type"])

    transpiled_ansatz = transpile(
        logical_ansatz,
        basis_gates=hardware_cfg["basis_gates"],
        coupling_map=coupling_map,
        optimization_level=3,
        seed_transpiler=123,
    )

    estimator, noise_model = build_estimator(
        hardware_name=hardware_name,
        use_noise=use_noise,
        p_single=p_single,
        p_double=p_double,
        shots=shots,
    )

    rng = np.random.default_rng(seed)
    initial_point = rng.uniform(-0.1, 0.1, size=transpiled_ansatz.num_parameters)

    estimator_log = []

    def cost_function(params):
        pub = (transpiled_ansatz, hamiltonian, [params])
        result = estimator.run([pub]).result()
        energy = float(result[0].data.evs[0])
        total_energy = energy  + classical_shift #+ nuclear_repulsion
        estimator_log.append(total_energy)
        return energy

    result = minimize(
        cost_function,
        x0=initial_point,
        method=method,
        options={"maxiter": maxiter},
    )

    final_energy = result.fun + classical_shift #+ nuclear_repulsion

    return {
        "molecule": molecule_config["atom"],
        "method": method,
        "hardware": hardware_name,
        "hardware_label": hardware_cfg["label"],
        "ansatz_type": ansatz_type,
        "reference_energy": molecule_config["reference_energy"],
        "final_energy": final_energy,
        "estimator_log": estimator_log,
        "result": result,
        "transpiled_ansatz": transpiled_ansatz,
        "depth": transpiled_ansatz.depth(),
        "size": transpiled_ansatz.size(),
        "num_2q": sum(
            1 for instr in transpiled_ansatz.data if instr.operation.num_qubits == 2
        ),
        "use_noise": use_noise,
        "p_single": p_single if use_noise else None,
        "p_double": p_double if use_noise else None,
        "shots": shots if use_noise else None,
        "noise_model": noise_model,
    }


def run_vqe_multi(
    circuit,
    hamiltonian,
    nuclear_repulsion,
    estimator,
    methods: list[str] | None = None,
    maxiter: int = 200,
    seed: int | None = None,
    classical_shift: float = 0.0,
    ansatz_type: str | None = None,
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
        methods = ["COBYLA", "BFGS", "Nelder-Mead"]

    rng = np.random.default_rng(seed)
    if ansatz_type in {"ucc", "uccsd"}:
        initial_params = np.zeros(circuit.num_parameters)
    else:
        initial_params = rng.uniform(-0.1, 0.1, circuit.num_parameters)
  
    results: dict = {}
    for m in methods:
        cost_fn, energy_history, theta_history = make_cost_function(
            circuit, hamiltonian, estimator, nuclear_repulsion,classical_shift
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


def build_superconducting_circuit(
    ansatz_type: ansatzType,
    num_qubits: int,
    layers: int = 2,
    num_spatial_orbitals: int | None = None,
    num_particles: tuple[int, int] | None = None,
    optimization_level: int = 3,
) -> QuantumCircuit:
    """Build and transpile an ansatz circuit for superconducting hardware.

    Creates the specified ansatz, then transpiles it to the native
    superconducting gate set (``rz``, ``sx``, ``x``, ``cx``) with a
    linear-nearest-neighbour coupling map.

    Parameters
    ----------
    ansatz_type : ansatzType
        One of ``"ry_cnot"``, ``"uccsd"``, ``"ucc"``, ``"heuristic"``,
        ``"hardware_efficient"``.
    num_qubits : int
        Number of qubits (ignored for UCC-based ansatze, where the qubit
        count is determined by *num_spatial_orbitals* / *num_particles*).
    layers : int
        Number of repetition layers (used by ``ry_cnot`` and
        ``hardware_efficient``).
    num_spatial_orbitals : int | None
        Required for ``"uccsd"`` and ``"ucc"`` ansatze.
    num_particles : tuple[int, int] | None
        ``(n_alpha, n_beta)`` electron counts; required for UCC ansatze.
    optimization_level : int
        Qiskit transpiler optimisation level (0–3, default 3).

    Returns
    -------
    QuantumCircuit
        Transpiled circuit targeting superconducting hardware (CX, linear NN).
    """
    hw_cfg = hardware_configs["superconducting"]

    if ansatz_type in ("ry_cnot", "heuristic"):
        logical_ansatz = build_ry_cnot_ansatz(num_qubits, layers=layers)
    elif ansatz_type == "uccsd":
        if num_spatial_orbitals is None or num_particles is None:
            raise ValueError(
                "num_spatial_orbitals and num_particles are required for uccsd"
            )
        logical_ansatz = build_uccsd_ansatz(num_spatial_orbitals, num_particles)
    elif ansatz_type == "ucc":
        if num_spatial_orbitals is None or num_particles is None:
            raise ValueError(
                "num_spatial_orbitals and num_particles are required for ucc"
            )
        logical_ansatz = build_ucc_ansatz(num_spatial_orbitals, num_particles)
    elif ansatz_type == "hardware_efficient":
        logical_ansatz = hardware_efficient_ansatz(num_qubits, reps=layers)
    else:
        raise ValueError(f"Unknown ansatz_type: {ansatz_type}")

    coupling_map = get_coupling_map(logical_ansatz.num_qubits, hw_cfg["coupling_type"])
    return transpile(
        logical_ansatz,
        basis_gates=hw_cfg["basis_gates"],
        coupling_map=coupling_map,
        optimization_level=optimization_level,
        seed_transpiler=123,
    )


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
    from qiskit_nature.second_q.mappers import JordanWignerMapper

    mapper = JordanWignerMapper()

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
    excitation_type: str = "s",
):
    """Build a UCC ansatz with HartreeFock initial state via ParityMapper.

    Parameters
    ----------
    num_spatial_orbitals : int
        Number of spatial orbitals in the active space.
    num_particles : tuple[int, int]
        (n_alpha, n_beta) electron counts.
    excitation_type : str
        Type of excitation to include in the ansatz.


    Returns
    -------
    UCC
        Parameterised UCC circuit ready for VQE.
    """
    from qiskit_nature.second_q.circuit.library import HartreeFock, UCC
    from qiskit_nature.second_q.mappers import JordanWignerMapper

    mapper = JordanWignerMapper()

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
        excitations=excitation_type,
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

    params = ParameterVector("theta", n_qubits * layers)
    qc = QuantumCircuit(n_qubits)

    p = 0
    for _ in range(layers):
        for q in range(n_qubits):
            qc.ry(params[p], q)
            p += 1

        for q in range(n_qubits - 1):
            qc.cx(q, q + 1)

        if n_qubits > 2:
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


def hardware_efficient_ansatz(qubits):
    qc = QuantumCircuit(qubits)

    reps = 1
    entangle_angle = np.pi / 2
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


def build_hea_ti_ansatz(
    n_qubits=4,
    reps=2,
    entangler="rxx",
    fixed_entangler=False,
    all_to_all=True,
    fixed_angle=np.pi / 2,
):
    """
    HEA-TI-style layered ansatz:
        [local rotations] + [global entangler block]
    repeated 'reps' times.

    Parameters
    ----------
    n_qubits : int
        Number of qubits.
    reps : int
        Number of layers.
    entangler : str
        Supported: "rxx", "cx".
    fixed_entangler : bool
        If True:
            - rxx uses a fixed angle 'fixed_angle'
            - cx is naturally fixed
        If False:
            - rxx gets one trainable parameter per layer
    all_to_all : bool
        If True, entangle every pair (i, j) with i < j.
        If False, only nearest neighbors are entangled.
    fixed_angle : float
        Fixed angle for rxx if fixed_entangler=True.
    """
    qc = QuantumCircuit(n_qubits)

    # 3 local rotation parameters per qubit per layer
    n_local_params = reps * n_qubits * 3
    local_params = ParameterVector("θ", n_local_params)

    # one entangler parameter per layer for trainable rxx
    if entangler == "rxx" and not fixed_entangler:
        ent_params = ParameterVector("φ", reps)
    else:
        ent_params = None

    idx = 0

    for layer in range(reps):
        # local single-qubit rotations
        for q in range(n_qubits):
            qc.rx(local_params[idx], q)
            idx += 1
            qc.ry(local_params[idx], q)
            idx += 1
            qc.rz(local_params[idx], q)
            idx += 1

        # choose connectivity
        if all_to_all:
            pairs = [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
        else:
            pairs = [(q, q + 1) for q in range(n_qubits - 1)]

        # entangler block
        if entangler == "rxx":
            angle = fixed_angle if fixed_entangler else ent_params[layer]
            for i, j in pairs:
                qc.rxx(angle, i, j)

        elif entangler == "cx":
            for i, j in pairs:
                qc.cx(i, j)

        else:
            raise ValueError(f"Unsupported entangler: {entangler}")
        qc.barrier()

    return qc


def run_vqe_for_entangler(
    entangler_type, n_qubits=4, reps=2, maxiter=200, optimizer="COBYLA"
):
    global ansatz, energy_history, theta_from_optimizer

    if entangler_type == "rxx":
        fixed_entangler = True
        all_to_all = True  # ion-style
    elif entangler_type == "cx":
        fixed_entangler = True
        all_to_all = False  # superconducting-style
    else:
        raise ValueError(f"Unsupported entangler_type: {entangler_type}")

    ansatz = build_hea_ti_ansatz(
        n_qubits=n_qubits,
        reps=reps,
        entangler=entangler_type,
        fixed_entangler=fixed_entangler,
        all_to_all=all_to_all,
    )

    initial_params = np.random.uniform(-np.pi, np.pi, ansatz.num_parameters)

    from qiskit.primitives import StatevectorEstimator

    cost_function, energy_history, theta_history = make_cost_function(
        circuit=ansatz,
        hamiltonian=build_molecule_hamiltonian_jw(
            atom="H 0 0 0; H 0 0 0.735",
            basis="sto3g",
            charge=0,
            spin=0,
        )[0],
        estimator=StatevectorEstimator(),
        nuclear_repulsion=0.0,
    )

    result = minimize(
        cost_function, initial_params, method=optimizer, options={"maxiter": maxiter}
    )

    return {
        "entangler": entangler_type,
        "all_to_all": all_to_all,
        "fixed_entangler": fixed_entangler,
        "result": result,
        "history": energy_history,
        "params": theta_history,
        "num_parameters": ansatz.num_parameters,
        "circuit": ansatz,
    }
