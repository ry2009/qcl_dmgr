# Multi-M Scaling Roadmap

This note captures the upcoming “medium-term” work discussed with the PI for learning observables across multiple bond dimensions.

## Dataset sketch

1. **Select representative Hamiltonian points**
   - At least one clearly gapped system, one critical-ish, and one “never converges / linear scaling” case.
   - For each point, log the physical control parameters (couplings, geometry tags, etc.).
2. **Compute DMRG at multiple bond dimensions**
   - Target a cheap ladder, e.g. \(M \in \{64, 128, 256, 512\}\) per instance.
   - Store the raw observable \(O(M_k)\), the TRE, single-site entropies, and the same graph features we already consume.
3. **Persist as a compact bundle**
   - Reuse `DeltaMLDataset`, but group samples by `(system_id, parameter_set)` so we can retrieve the per-M sequence quickly.
   - Save a metadata JSON per system with: list of bond dimensions, log TRE range, and a coarse “phase” label if known.

## Architecture concept

1. **Per-M encoder (reuse current Hybrid Attention)**
   - Run the TRE-biased hybrid block on each \(M_k\) graph independently → embedding \(h_k\).
   - Augment the global feature with \(\log M_k\) so the encoder knows which M it saw.
2. **Cross-M attention layer**
   - Treat \(\{h_k\}\) as a short sequence ordered by \(\log M_k\).
   - Add sinusoidal positional encodings based on \(\log M_k\).
   - Run a tiny Transformer block (2 heads, 1–2 layers) to learn the shape of \(O(M)\) along the M-axis.
3. **Scaling-law head**
   - Predict parameters of two interpretable families:
     - Convergent: \(O(M) = O_\infty + c \, M^{-\alpha}\).
     - Linear: \(O(M) = a + bM\).
   - Use a gating classifier (fed by the cross-M embedding + global physics tags) to interpolate between the two, or export both and let downstream scripts choose.
   - Report \(O_\infty\) and \(b\) explicitly to scientists, alongside a confidence score derived from TRE variance.

## Evaluation plan

1. **Train on multi-M bundle, validate on held-out systems**
   - Baseline: naive extrapolation using only the highest M.
   - Metric: RMSE on \(O_\infty\) and on the full curve \(O(M)\).
2. **Ablate**
   - No cross-M attention (mean of \(h_k\)).
   - No physics bias in attention.
3. **Report**
   - Plots of predicted vs true curves for each regime.
   - Table of extrapolated \(O_\infty\) errors and inferred slopes \(b\).

Once we have this scaffold, we can plug in larger lattices and the sparse long-range edges described in the “long-term” goal.

