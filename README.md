# QC_DMRG_pred: Quantum Chemistry Delta-ML Framework

This repository contains a Delta Machine Learning (Delta-ML) approach for predicting energy corrections in Quantum Chemistry calculations using Density Matrix Renormalization Group (DMRG) methods. This code accompanies the article "Quantum Chemical Density Matrix Renormalization Group Method Boosted by Machine Learning".

## Repository Structure

```
QC_DMRG_pred/
├── README.md                         # This file
├── core/                             # Core implementation
│   ├── models/                       # ML model implementations
│   │   ├── advanced_delta_ml_model.py  # Advanced Delta-ML model
│   │   ├── delta_ml_model.py         # Original Delta-ML model
│   │   ├── simple_mpgnn.py           # Simple message-passing GNN
│   │   ├── bayesian_models.py        # Bayesian model implementations
│   │   └── simple_quantum_model.py   # Simple quantum model
│   ├── processors/                   # Data processing implementations
│   │   ├── improved_dmrg_processor.py  # Improved DMRG processor
│   │   ├── dmrg_data_processor.py    # Original DMRG data processor
│   │   └── spin_data_processor.py    # Spin data processor
│   └── utils/                        # Utility functions and scripts
│       ├── train_advanced_gnn.py     # Advanced GNN training
│       ├── train_bayesian.py         # Bayesian model training
│       ├── train_mpgnn.py            # MPGNN training
│       ├── train_standard_gnn.py     # Standard GNN training
│       ├── predict.py                # Prediction utilities
│       ├── count_data.py             # Data counting utilities
│       └── check_bond_dims.py        # Bond dimension checking
├── analysis/                         # Analysis tools
│   ├── scaling/                      # Scaling analysis
│   │   ├── run_orbital_scaling_tests.py  # Orbital scaling tests
│   │   └── orbital_scaling_analysis.py   # Scaling analysis
│   └── reporting/                    # Analysis reporting
│       ├── analyze_dmrg_data.py      # DMRG data analysis
│       ├── analyze_predictions.py    # Prediction analysis
│       └── delta_ml_exploration.py   # Delta-ML exploration
├── scripts/                          # Runner scripts
│   ├── run_advanced_gnn.sh           # Advanced GNN runner
│   ├── run_bayesian_gnn.sh           # Bayesian GNN runner
│   ├── run_comparison.sh             # Comparison runner
│   ├── run_comparison_vs_paper.sh    # Paper comparison runner
│   ├── run_delta_ml_analysis.sh      # Delta-ML analysis runner
│   ├── run_dmrg.py                   # DMRG runner
│   ├── run_mpgnn.sh                  # MPGNN runner
│   ├── run_prediction.sh             # Prediction runner
│   └── run_gnn_prediction            # GNN prediction binary
├── data/                             # Data directory
│   ├── train/                        # Training data
│   ├── test/                         # Test data
│   ├── test_metadata.json            # Test metadata
│   └── visualization/                # Visualization outputs
│       ├── actual_vs_predicted.png   # Prediction visualization
│       ├── energy_comparison.png     # Energy comparison
│       ├── error_vs_entropy.png      # Error vs entropy
│       ├── error_vs_size.png         # Error vs size
│       └── error_vs_truncation.png   # Error vs truncation
├── docs/                             # Documentation
│   ├── IMPROVED_MODEL_README.md      # Improved model documentation
│   ├── dmrg_data_summary.md          # DMRG data summary
│   └── delta_ml_summary.md           # Delta-ML summary
└── hamiltonian_research/             # Hamiltonian experimentation framework
    ├── README.md                     # Guide for Hamiltonian researchers
    ├── run_experiment.py             # Entry point for Hamiltonian experiments
    ├── docs/                         # Documentation for Hamiltonian research
    ├── examples/                     # Example Hamiltonian implementations
    └── src/                          # Source code for Hamiltonian integration
```

## Main Components

1. **Core Implementation**:
   - **Models**: Various ML model implementations for Delta-ML
   - **Processors**: Data processing modules for DMRG output
   - **Utils**: Training, prediction, and utility functions

2. **Analysis Tools**:
   - **Scaling**: Analysis of how the model scales with system size
   - **Reporting**: Tools for analyzing and reporting results

3. **Hamiltonian Research Framework**:
   - A dedicated framework for physicists to experiment with different Hamiltonian models
   - See `hamiltonian_research/README.md` for detailed information

## Quick Start

1. **Train the standard Delta-ML model**:
   ```bash
   python -m core.models.advanced_delta_ml_model
   ```

2. **Run scaling analysis**:
   ```bash
   python -m analysis.scaling.run_orbital_scaling_tests
   ```

3. **Experiment with custom Hamiltonians**:
   ```bash
   cd hamiltonian_research
   python run_experiment.py --model combined --U 4.0 --J 0.15
   ```

## Documentation

For detailed information on the implementation and usage, see the documentation in the `docs/` directory.

## Notes on the Implementation

- The Delta-ML approach predicts the energy difference between low and high bond dimension DMRG calculations
- The model uses a graph neural network architecture to capture the correlations between orbitals
- Current scaling analysis shows the model scales cubically with system size, with a maximum feasible orbital size of approximately 271 orbitals (based on a 24-hour training limit)

# QC_DMRG_pred
This repository contains the test and train data together with trained model from article "Quantum Chemical Density Matrix Renormalization Group Method Boosted by Machine Learning"

The module is aimed to predict static correlation energy for polycyclic aromatic hydrocarbons based
on low-bond DMRG calculations and correlation information.
See /url/of/the/article for more details.

To get prediction run:

        ./run_gnn_prediction dmrg_file

where dmrg_file is file containing all necessary information on low-bond DMRG calculation.
dmrg_file can be either in palin format or in fromat of MOLMPS output file.

PLAIN FORMAT

This is text file with the following content (assuming there are N orbitals in the system):

        1 line          -       float: Hartree-Fock energy, Ha
        2 line          -       float: low bond DMRG energy, Ha
        3 line          -       float: truncation error
        4 line          -       integers: occupation numbers for each orbital
        5 line
        ---             -       integer, float: orbital index (counting from 1), the corresponding single-site entropy
        (5+N) line
        (3+N) line
        ---             -       integer, integer, float: first orbital index, second orbital index, the corresponding two-site entropy
        EOF

See for examples in directory /test

YOUR OWN FILE FORMAT

It is possible to use your own file format, but in this case a function for reading the data must be provided.

Create a module any_name_you_wish.py. Define inside function

        def read_data_():

It must end with

                return norbs, TRE, energies, occupations, entrop1, entrop2

where

        norbs           -       int, number of orbitals
        TRE             -       float, truncation error
        energies        -       1D array, [2 floats], first: Hartree-Fock energy, Ha; second: low bond DMRG energy, Ha
        occupations     -       1D array, [norbs ints], occupation numbers for each orbital
        entrop1         -       1D array, [norbs float], single-site entropies for each orbital
        entrop2         -       2d array, [norbs [norbs float]], two-site entropies for each orbital-orbtial pair

To get prediction in this case run:

        ./run_gnn_prediction dmrg_file any_name_you_wish
