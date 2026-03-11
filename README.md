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

Does ion-trap-native ansatz combined with simple error mitigation improve VQE accuracy at fixed circuit budget?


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
<!-- Include your results, conclusions, limitations, and future work here, or upload a separate max 2-page PDF/Markdown file and link it. -->

- **Problem Addressed:** [Text]
- **Methodology & Reasoning:** [Text]
- **Results Obtained:** [Text]
- **Conclusions & Limitations:** [Text]

## 🏆 Evaluation Criteria Reference
- **Submission:** Technical Validity, Implementation Quality, Insight & Interpretation, Creativity, Reproducibility, Ambition.
- **Presentation:** Clarity of Communication, Understanding of the Topic, Visual & Oral Delivery. (10 minutes presentation + 5 minutes Q&A)
