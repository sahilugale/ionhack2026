from new_simultion_utils import export_results, run_active_space_experiment


if __name__ == "__main__":
    results = run_active_space_experiment(
        molecule="LiH",
        atom="Li 0 0 0; H 0 0 1.5",
        basis="sto3g",
        mapper_name="parity",
        active_electrons=2,
        active_orbitals=3,
        ansatz_type="HEA_RING",
        hea_layers=2,
        optimizers=("COBYLA", "SLSQP", "NFT"),
        fci_energy=-7.8633,
        maxiter=50,
    )

    export_results(
        results,
        molecule="LiH",
        ansatz="HEA",
        filename="LiH_ActiveSpace_Custom_HEA_Analytics.json",
    )
