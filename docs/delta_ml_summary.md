# Δ-ML Results Summary

## Overview
This report summarizes the results of implementing the Δ-ML approach for DMRG energy predictions as described in the reference paper. The Δ-ML approach uses a Graph Neural Network to predict the energy difference between low-level (M=256) and high-level (M=1024) DMRG calculations.

## Data Summary

- Test systems:        7
- Training systems:        3
- Bond dimensions analyzed: 256, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096
- Δ-ML pairs: Low bond dim (M=256) → High bond dim (M=1024)

## Graph Construction
- Node features: Single-site entropy, normalized orbital occupation
- Edge features: Mutual information (threshold = 0.004)
- Global features: Truncation error (log scale)

## Model Architecture
- Message-passing layers: 3
- Hidden dimension: 64
- Residual connections: Yes
- Global feature integration: At each message-passing step
- Total parameters: ~25,000

## Model Performance
Run the full pipeline to generate performance metrics.

## Visualizations
Run the full pipeline to generate visualizations.

## Next Steps
1. Execute the complete Δ-ML pipeline
2. Analyze performance metrics
3. Compare with paper results
