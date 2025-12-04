# Role of the Hamiltonian in the ∆-ML Workflow

In our ∆‑ML workflow the Hamiltonian itself isn't directly modified or "learned" by the ML model. Instead, here's how it fits into our codebase and workflow:

## 1. Role of the Hamiltonian in DMRG Calculations

- In quantum chemistry, we work with the many-electron Hamiltonian (usually the electronic Hamiltonian under the Born–Oppenheimer approximation), which contains one-electron (kinetic + nuclear attraction) and two-electron (electron–electron repulsion) terms.
- When you run a DMRG calculation, the Hamiltonian is represented in a chosen orbital (active) space and is used to compute the ground (or low-lying excited) state energy and the associated wave function.  
- Importantly, as part of the DMRG process, various quantities are computed—such as the energy, truncation error (TRE), and quantum entanglement measures (like single-site entropies and mutual information)—that capture how well the wave function is represented.

## 2. Interaction with the ∆‑ML Model

- The ∆‑ML model is built on top of these DMRG outputs. Specifically, you first perform a low-bond-dimension DMRG calculation (which is computationally cheaper but less accurate) and obtain its energy and associated features (entropies, TRE, etc.).
- The "delta" in ∆‑ML refers to the energy correction:  
  ```
  ΔE = E_high - E_low
  ```
  Here, E_low is the energy computed with a low bond dimension and E_high is the more accurate energy computed with a high bond dimension.
- The ML model uses the features extracted from the low-bond-dimension calculation (which indirectly encode information about the Hamiltonian and its action on the wave function) to predict ΔE. When added to E_low, this prediction gives an improved energy estimate.

## 3. In the Codebase

- The DMRG module (or processor) reads the output files generated from a DMRG calculation that used the Hamiltonian to compute energies and entanglement properties.
- These outputs (including the computed energies, truncation errors, and entropy measures) serve as the **input features** to the ML model.
- The ML model (a graph neural network in our implementation) is then trained to predict the energy correction ΔE.  
- Thus, while the Hamiltonian defines the physical problem and determines the raw outputs (energies and entanglement metrics), the ML model "sees" only these processed features. There is no direct interface in the ML code that manipulates the Hamiltonian operator.

## 4. Switching Hamiltonians

- If you decide to switch the Hamiltonian (for example, by changing the basis set or using a different level of theory in your DFT orbital generation), you would need to re-run the DMRG calculations. This will generate a new set of features (energies, entropies, TRE) corresponding to the new Hamiltonian.
- Once you have the new data, the ML model can be retrained on these new feature–correction pairs. The ML pipeline itself remains unchanged; it still predicts the delta ΔE based on the provided features.

## Summary

- **Input to the ∆‑ML model:**  
  - **Features:** Quantities such as single-site entropies, mutual information (two-site entropies), truncation error, and possibly orbital occupancy information—all of which stem from the DMRG calculation that used the Hamiltonian.
- **Output from the ∆‑ML model:**  
  - The energy correction (ΔE), which when added to the low-bond-dimension energy, approximates the high-bond-dimension (more accurate) energy.

So, while the Hamiltonian is central to the quantum chemical calculation and ultimately determines the accuracy of the energies and entanglement features, the ML model interacts with it only indirectly through these computed outputs. This separation allows us to "boost" the DMRG method without having to alter the Hamiltonian's role directly in the ML pipeline. 