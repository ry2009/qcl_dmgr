# QC-DMRG-Pred: Quantum Chemistry Delta-ML Framework for DMRG Energy Predictions

A machine learning framework for predicting Density Matrix Renormalization Group (DMRG) energies in quantum chemistry applications using delta-machine learning approaches.

## Overview

This project implements a delta-machine learning approach to predict high-accuracy DMRG energies for quantum chemistry systems. By combining baseline quantum chemistry methods with graph neural networks, we can achieve accurate predictions of correlation energies at a fraction of the computational cost.

## Project Structure

```
.
├── core/                  # Core functionality
│   ├── models/            # Machine learning models
│   ├── processors/        # Data processing utilities
│   └── utils/             # Utility functions
├── analysis/              # Analysis tools
│   ├── reporting/         # Reporting and visualization
│   └── scaling/           # Scaling analysis
├── scripts/               # Scripts for running experiments
├── data/                  # Data storage (not tracked in git)
├── docs/                  # Documentation
├── test/                  # Test data and test cases
├── train/                 # Training data
├── delta_ml_exploration/  # Delta-ML exploration and analysis
├── improved_dmrg_analysis/# Improved DMRG analysis tools
└── hamiltonian_research/  # Research on Hamiltonian representations
```

## Key Features

- Delta-ML approach for predicting DMRG energies
- Graph Neural Network models for molecular systems
- Scaling analysis for different system sizes
- Utilities for processing quantum chemistry data
- Visualization and reporting tools

## Hamiltonian Role in Delta-ML Workflow

The Hamiltonian plays a central role in our quantum chemistry calculations, but it interacts with the ML model indirectly. For a detailed explanation of how the Hamiltonian fits into our Delta-ML workflow, please see [docs/hamiltonian_role.md](docs/hamiltonian_role.md).

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/QC-DMRG-Pred.git
cd QC-DMRG-Pred

# Install dependencies
pip install -e .
```

## Usage

### Training a Model

```python
from core.utils.train_standard_gnn import train_model
from core.processors.dmrg_data_processor import DMRGDataProcessor

# Process data
processor = DMRGDataProcessor(data_path="path/to/data")
train_data, val_data, test_data = processor.process()

# Train model
model, metrics = train_model(train_data, val_data)
```

### Making Predictions

```python
from core.utils.predict import predict_energies
from core.models.delta_ml_model import DeltaMLModel

# Load model
model = DeltaMLModel.load("path/to/model")

# Make predictions
predictions = predict_energies(model, test_data)
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Contributors to the project
- Research institutions and funding sources
