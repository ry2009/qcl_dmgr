# Advanced GNN for DMRG Energy Prediction

This repository contains an improved Graph Neural Network (GNN) model for predicting DMRG correlation energies of quantum chemical systems. The model has been specifically enhanced to capture quantum effects and provide uncertainty quantification.

## Key Improvements

### Architecture Enhancements
- **Quantum-aware message passing**: Incorporates quantum mechanical principles into the message passing framework
- **Physics-informed attention**: Uses multi-head attention with quantum-specific features to focus on important interactions
- **Enhanced readout mechanism**: Combines multiple pooling strategies with a gating mechanism to better capture global molecular properties
- **Feature normalization**: Normalizes node and edge features to improve training stability and performance

### Training Improvements
- **Learning rate scheduling**: Uses cosine annealing schedule with warmup for better convergence
- **Mixed precision training**: Supports automatic mixed precision for faster training on compatible hardware
- **Gradient clipping**: Prevents exploding gradients for more stable training
- **Advanced regularization**: Combines dropout, weight decay, and early stopping to prevent overfitting

### Uncertainty Quantification
- **Monte Carlo Dropout**: Keeps dropout enabled at inference time to estimate prediction uncertainty
- **Error correlation analysis**: Examines the relationship between prediction uncertainty and actual errors
- **Molecule-specific uncertainty**: Identifies which molecules have higher prediction uncertainty

## Directory Structure

```
.
├── models.py                  # Contains model definitions including AdvancedDMRGNet
├── dmrg_data_processor.py     # Data loading and processing utilities
├── train_advanced_gnn.py      # Advanced training script with state-of-the-art techniques
├── predict_advanced.py        # Prediction script with uncertainty quantification
├── run_advanced_gnn.sh        # Shell script to run training and prediction
├── compare_performance.py     # Script to compare model performance with paper results
├── run_comparison.sh          # Script to run performance comparison
└── results/                   # Directory containing training results and predictions
```

## How to Use

### Training the Model

To train the advanced GNN model:

```bash
./run_advanced_gnn.sh
```

This script will:
1. Train the model with the optimized hyperparameters
2. Run predictions on the test data with uncertainty quantification
3. Save all results in the `results/advanced_gnn/` directory

### Model Parameters

The advanced model uses the following key parameters:

- **Hidden size**: 256 (larger than the original model)
- **Number of GNN layers**: 5 (deeper network)
- **Attention heads**: 8 (for multi-head attention)
- **Dropout rate**: 0.15 (for regularization and uncertainty estimation)
- **Pooling**: Combined approach using mean, max, and sum pooling
- **Learning rate**: 0.0001 (with cosine annealing schedule)
- **Weight decay**: 5e-4 (for regularization)

These parameters can be adjusted in the `run_advanced_gnn.sh` script.

### Running Predictions with Uncertainty

To run predictions on new data with uncertainty quantification:

```bash
python predict_advanced.py \
    --data_dir path/to/data \
    --model_path path/to/model.pt \
    --dropout_samples 20 \
    --output_dir path/to/output
```

### Comparing Performance

To compare the performance of different models:

```bash
./run_comparison.sh
```

This will generate comparison tables and visualizations in the `comparison_results/` directory.

## Interpreting Results

### Prediction Files

The prediction results include:

- `predictions.csv`: Per-molecule predictions with errors and uncertainty estimates
- `metrics.txt`: Overall performance metrics (RMSE, MAE, relative error)
- `true_vs_predicted.png`: Scatter plot of true vs. predicted energies
- `error_distribution.png`: Histogram of prediction errors
- `uncertainty_vs_error.png`: Scatter plot showing relationship between uncertainty and error

### Uncertainty Interpretation

The uncertainty values from Monte Carlo Dropout represent one standard deviation of the prediction distribution. A larger uncertainty value indicates lower confidence in the prediction. When interpreting the results:

1. **High uncertainty + high error**: The model correctly identifies difficult predictions
2. **High uncertainty + low error**: The model is overly cautious
3. **Low uncertainty + high error**: The model is overconfident (problematic)
4. **Low uncertainty + low error**: Ideal scenario

### Comparison Results

The comparison results include:

- `comparison_table.txt`: Table comparing our models with paper results
- `model_comparison.png`: Bar charts comparing performance metrics
- `model_by_molecule_heatmap.png`: Heatmap showing per-molecule performance
- `error_vs_size.png`: Analysis of how error scales with molecule size

## Citation

If you use this improved model in your research, please cite:

```
@article{our_paper,
  title={Improved Graph Neural Networks for DMRG Energy Prediction with Uncertainty Quantification},
  author={Our Team},
  journal={Journal of Quantum Chemistry},
  year={2023}
}
```

## Next Steps

Future improvements could include:

1. Incorporating additional quantum descriptors from the DMRG calculation
2. Extending the model to predict excited states and other properties
3. Implementing Bayesian Neural Networks for more principled uncertainty estimation
4. Exploring model distillation for faster inference
5. Developing transfer learning approaches from related quantum chemical tasks 