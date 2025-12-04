import argparse
import os
import sys
import re
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.processors.improved_dmrg_processor import (
    DeltaMLDataset,
    ImprovedDMRGProcessor,
)
from core.models.advanced_delta_ml_model import (
    AdvancedDeltaMLModel,
    SimpleDeltaMLModel,
    TREOnlyModel,
    HybridDeltaMLModel,
    FeatureNormalizer,
    apply_normalization,
)


def load_training_normalizer(train_dir: str, mi_threshold: float):
    """Build the training dataset and compute the feature normalizer."""
    train_dataset = DeltaMLDataset(
        data_dir=train_dir,
        bond_dim_pairs=None,
        mi_threshold=mi_threshold,
    )
    raw_train = [train_dataset[i] for i in range(len(train_dataset))]
    normalizer = FeatureNormalizer(raw_train)
    return normalizer


def _read_dmrg_header(file_path: str):
    """Extract HF energy, DMRG energy, and truncation error without parsing entropies."""
    with open(file_path, "r") as f:
        lines = f.readlines()

    nums = []
    for line in lines[:6]:
        match = re.search(r"-?\d+\.\d+(?:e[+-]?\d+)?", line.strip())
        if match:
            nums.append(float(match.group(0)))
        if len(nums) >= 2:
            break

    if len(nums) < 2:
        raise ValueError(f"Could not extract energies from {file_path}")

    truncation_error = 0.0
    for line in lines[2:10]:
        stripped = line.strip()
        if re.match(r"^-?\d+\.\d+(?:e[+-]?\d+)?$", stripped):
            truncation_error = float(stripped)
            break

    return nums[0], nums[1], truncation_error


def collect_prediction_samples(data_dir: str, mi_threshold: float):
    """Create data objects for every (low -> max high) bond dimension pair."""
    samples = []
    metadata = []

    for root, _, files in os.walk(data_dir):
        dmrg_files = [f for f in files if f.endswith("_m")]
        if not dmrg_files:
            continue

        system_name = os.path.basename(root)
        file_map = {}
        for fname in dmrg_files:
            try:
                bond_dim = int(fname.split("_")[0])
                file_map[bond_dim] = os.path.join(root, fname)
            except ValueError:
                continue

        if len(file_map) < 2:
            continue

        high_dim = max(file_map.keys())
        high_hf, high_dmrg, high_tre = _read_dmrg_header(file_map[high_dim])

        for bond_dim in sorted(file_map.keys()):
            if bond_dim >= high_dim:
                continue

            try:
                low_proc = ImprovedDMRGProcessor(file_map[bond_dim], mi_threshold, system_name)
            except Exception as exc:
                print(f"Skipping {system_name} M={bond_dim}: {exc}")
                continue
            data = low_proc.to_pyg_data()
            delta_energy = high_dmrg - low_proc.dmrg_energy
            data.y = torch.tensor([delta_energy], dtype=torch.float)
            data.low_dmrg_energy = torch.tensor([low_proc.dmrg_energy], dtype=torch.float)
            data.high_dmrg_energy = torch.tensor([high_dmrg], dtype=torch.float)
            data.low_bond_dim = torch.tensor([bond_dim], dtype=torch.int)
            data.high_bond_dim = torch.tensor([high_dim], dtype=torch.int)
            data.system_name = system_name

            samples.append(data)
            metadata.append(
                {
                    "system": system_name,
                    "file_path": file_map[bond_dim],
                    "low_bond_dim": bond_dim,
                    "high_bond_dim": high_dim,
                    "hf_energy": low_proc.hf_energy,
                    "low_dmrg_energy": low_proc.dmrg_energy,
                    "high_dmrg_energy": high_dmrg,
                    "truncation_error": low_proc.truncation_error,
                    "num_orbitals": low_proc.num_orbitals,
                    "high_truncation_error": high_tre,
                    "true_delta": delta_energy,
                }
            )

    return samples, metadata


def load_model(model_dir, sample, hidden_dim, num_layers, device, model_variant, use_residual=False):
    """Instantiate the model and load pretrained weights."""
    node_dim = sample.x.shape[1]
    edge_dim = sample.edge_attr.shape[1] if sample.edge_attr.numel() > 0 else 1
    global_dim = sample.global_feature.shape[-1] if sample.global_feature.ndim > 1 else 1
    if model_variant == "simple":
        model = SimpleDeltaMLModel(
            node_dim=node_dim,
            edge_dim=edge_dim,
            global_dim=global_dim,
            hidden_dim=hidden_dim,
        ).to(device)
    elif model_variant == "tre":
        model = TREOnlyModel(
            global_dim=global_dim,
            hidden_dim=hidden_dim,
        ).to(device)
    elif model_variant == "hybrid":
        model = HybridDeltaMLModel(
            node_dim=node_dim,
            edge_dim=edge_dim,
            global_dim=global_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        ).to(device)
    else:
        model = AdvancedDeltaMLModel(
            node_dim=node_dim,
            edge_dim=edge_dim,
            global_dim=global_dim,
            hidden_dim=hidden_dim,
            n_layers=num_layers,
            use_residual=use_residual,
        ).to(device)

    checkpoint_path = os.path.join(model_dir, "best_model.pt")
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def run_inference(model, normalizer, samples, metadata, batch_size, device):
    """Run the model over all samples and collect prediction rows."""
    normalized_samples = apply_normalization(samples, normalizer)
    loader = DataLoader(normalized_samples, batch_size=batch_size, shuffle=False)

    rows = []
    meta_iter = iter(metadata)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            outputs = model(batch).cpu().numpy()
            
            for pred_norm in outputs:
                meta = next(meta_iter)
                pred_delta = normalizer.denormalize_target(float(pred_norm))
                true_delta = meta["true_delta"]
                low_energy = meta["low_dmrg_energy"]
                high_energy = meta["high_dmrg_energy"]
                
                rows.append(
                    {
                        **meta,
                        "pred_delta": pred_delta,
                        "true_delta": true_delta,
                        "dmrg_error_mHa": (high_energy - low_energy) * 1000,
                        "ml_error_mHa": (high_energy - (low_energy + pred_delta)) * 1000,
                        "ml_corrected_energy": low_energy + pred_delta,
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Generate ML predictions per bond dimension")
    parser.add_argument("--train-dir", default="train")
    parser.add_argument("--test-dir", default="test")
    parser.add_argument("--model-dir", default="results/delta_ml_results_22")
    parser.add_argument("--output-csv", default="analysis/reporting/ml_predictions.csv")
    parser.add_argument("--mi-threshold", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--use-residual", action="store_true")
    parser.add_argument(
        "--model-variant",
        choices=["advanced", "simple", "tre", "hybrid"],
        default="advanced",
        help="Select which trained architecture to load",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)

    print("Fitting normalizer from training data...")
    normalizer = load_training_normalizer(args.train_dir, mi_threshold=args.mi_threshold)

    print("Collecting prediction samples...")
    samples, metadata = collect_prediction_samples(args.test_dir, args.mi_threshold)
    if not samples:
        raise RuntimeError("No prediction samples found in test directory.")

    print(f"Loaded {len(samples)} samples across {len(set(m['system'] for m in metadata))} systems.")

    print("Loading trained model...")
    model = load_model(
        args.model_dir,
        samples[0],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        device=device,
        model_variant=args.model_variant,
        use_residual=args.use_residual,
    )

    print("Running inference...")
    rows = run_inference(model, normalizer, samples, metadata, args.batch_size, device)

    df = pd.DataFrame(rows)
    df.sort_values(["system", "low_bond_dim"], inplace=True)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved detailed predictions to {args.output_csv} ({len(df)} rows).")


if __name__ == "__main__":
    main()

