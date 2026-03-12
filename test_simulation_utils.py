import numpy as np
import matplotlib.pyplot as plt
from qiskit import transpile
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
from qiskit_nature.second_q.mappers import ParityMapper
from scipy.optimize import minimize
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.units import DistanceUnit
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_aer import AerSimulator
from qiskit.primitives import BackendEstimatorV2
from qiskit.transpiler import CouplingMap
from typing import Literal

from simulation_utils import run_vqe, hydrogen_config, lih_config
from plotting_utils import plot_vqe_convergence





ansatz_types = [
    "ry_cnot",
    "uccsd",
    "ucc",
    "heuristic",
    "hardware_efficient"]



results = run_vqe(
    molecule_config=hydrogen_config,
    ansatz_type="ucc",
    hardware_name="superconducting",
    method="COBYLA",
    maxiter=500)


plot_vqe_convergence(results, exact_energy=lih_config["reference_energy"], title="VQE Convergence for H2 with UCC Ansatz")







