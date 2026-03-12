# Ion Hack 2026

Welcome to the team repository for **Ion Hack 2026**!


- **Dates**: March 11–13, 2026
- **Location**: Rotunda (Building 16.4/Room 301), Jülich Supercomputing Centre
- **Deadline**: Friday, March 13 — 09:00

---

## 🤝 Collaboration & Best Practices
To work effectively as a team and maximize our score, please use this repository for **all** your code changes.

If you are unfamiliar with Git/GitLab, please review the official JSC tutorial:
👉 [GitLab JSC Help & Tutorials](https://gitlab.jsc.fz-juelich.de/help/tutorials/_index.md)


Please refer to the [Participant Guide](Ion Hack 2026 Participant Guide.pdf) for more information.

**Git Guidelines:**
- **Version Control:** Commit your code often with clear, descriptive messages. Use branches for testing out different ideas.
- **Reproducibility:** Ensure that code, simulations, and results can be easily reproduced (e.g., using `requirements.txt` or `pyproject.toml`). The judges explicitly award **bonus points** for efficient and reproducible use of the JUNIQ/JSC cloud environment!
- **Documentation:** Keep the files organized in the repository and document your helper scripts and notebooks properly.

Please fill in the following fields before the deadline to make Judges' lives easier:

---

## 🎯 Chosen Challenge
**Task [1] — [VQE]** 

<ins>Challenge details</ins>
* Molecules tested: $H_2$ on 4 qubits and $LiH$ on 12 qubits
* Hardware-native ansatz for ion traps: implement all-to-all connectivity rx, rz, rxx
* Metrics used to evaluate results: number of iterations required by different optimizers (COBYLA, SLQSP, NFT) to reach convergence, precision of the ontained result 

## Project installation
This project uses [**uv**](https://docs.astral.sh/uv/) for environment and dependency management.  

On Linux or macOS:
```sh
uv venv
source .venv/bin/activate
```
On Windows: 
```sh
uv venv
.venv\Scripts\activate
```

**Default installation**
Move into the project directory and run 
```sh
uv pip install .
```

**Developer installation**
Install the project in editable mode:
```sh
uv pip install -e ".[dev]"
```

## 📂 Repository File Overview
Here is a list of important files in this repository and their purpose:

| File / Folder | Purpose |
| --- | --- |
| `solution.ipynb` | Main workflow and results (example) |
| `utils.py` | Helper functions (example) |
| `figures.ipynb`| Visualizations (example) |
| `Ion Hack 2026 Participant Guide.pdf` | Official participant guide |

*(Update the table above as you add more files to the repository)*

## ☁️ Infrastructure Setup
Code and simulations will be run on the **JUNIQ Cloud** using trapped-ion quantum computing hardware.

To run the environment:
1. Log into the JUNIQ-Cloud Portal: https://juniq.fz-juelich.de/hub/login
2. Start the JupyterLab Session for this hackathon: https://juniq.fz-juelich.de/workshops/ion_hack_2026


## 📜 Solution Summary
The objective of this project is to investigate whether Variational Quantum Eigensolver (VQE) implementations based on ion-trap–native ansätze can provide practical advantages when executed on trapped-ion architectures under realistic noise conditions. In particular, we compare several ansatz constructions that have been proposed in the literature and evaluate their performance using different classical optimization strategies.

The study focuses on a comparative analysis between trapped-ion implementations and superconducting-qubit approaches. To this end, we executed simulations both with ion-trap–inspired circuit structures and with circuit models adapted to superconducting hardware constraints. This comparison allows us to evaluate how architectural features such as qubit connectivity and entangling-gate structure influence the performance of VQE within a fixed circuit budget.

All implementations were developed using the **Qiskit** ecosystem and related libraries. Some of the numerical simulations were executed on the **JUNIQ** computing infrastructure by creating a dedicated virtual environment and installing the project dependencies.

### Problem Addressed

The central question explored in this work is whether a **hardware-native ansatz designed for trapped-ion devices**, combined with simple error-mitigation techniques, can improve the accuracy of VQE calculations when the circuit depth and number of gates are constrained. 

### Methodology
The investigation begins with the implementation of a basic VQE workflow applied to an $H_2$ molecule that can be simulated on 4 qubits. Starting from this baseline model, we explored several ansatz families, including hardware-efficient constructions and chemically motivated circuits such as UCC and UCCSD. Each ansatz was tested using different classical optimizers in order to evaluate convergence behavior and sensitivity to noise.

The simulations incorporate realistic noise models that approximate the characteristics of trapped-ion and superconducting devices. We also evaluated the effect of simple error-mitigation strategies on the final energy estimates. Performance was assessed using metrics such as convergence stability, final ground-state energy accuracy, and circuit complexity (e.g., number of entangling gates).

### Results
Within this framework, we implemented and tested multiple ansatz constructions and optimization strategies. The experiments demonstrate that this strategy can stabilize the optimization process and improve the quality of the estimated ground-state energies compared with naïve optimization methods.

### Conclusions and Limitations
Although the results indicate promising behavior for ion-trap–native circuits in simulation, the present study has several limitations. First, the circuits were not executed on real trapped-ion hardware; therefore, the conclusions rely on simulated noise models rather than experimental data. Improving the accuracy of the noise model would provide a more reliable evaluation of hardware performance.

In addition, the study focuses only on the hydrogen molecule. Future work could extend the analysis to larger or more chemically relevant molecules in order to better evaluate the scalability of the approach. Finally, further improvements on the emulations could be achieved by adapting the simulations more closely to currently available hardware accelerators and execution backends.

## 🏆 Evaluation Criteria Reference
- **Submission:** Technical Validity, Implementation Quality, Insight & Interpretation, Creativity, Reproducibility, Ambition.
- **Presentation:** Clarity of Communication, Understanding of the Topic, Visual & Oral Delivery. (10 minutes presentation + 5 minutes Q&A)
