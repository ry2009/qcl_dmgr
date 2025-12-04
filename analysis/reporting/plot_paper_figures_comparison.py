import argparse
import os
from collections import OrderedDict

import matplotlib.pyplot as plt
import pandas as pd

SYSTEM_MAP = OrderedDict(
    [
        ("1.C22H12_triangulene_s0", "I (singlet)"),
        ("2.C32H14_ovalene", "II"),
        ("3.C40H20", "III"),
        ("5.C26N7H11", "V"),
    ]
)

STATE_GROUPS = {
    "I": ("1.C22H12_triangulene_s0", "1.C22H12_triangulene_t1", -0.02375),
    "IV": ("4.C44H18_peripentacene_s1", "4.C44H18_peripentacene_t1", 0.00478),
}

PALETTE = [
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def plot_error_curves(ax, df_dmrg, model_curves, title):
    dmrg_sorted = df_dmrg.sort_values("low_bond_dim")
    dmrg_curve = -dmrg_sorted["dmrg_error_mHa"]
    ax.plot(
        dmrg_sorted["low_bond_dim"],
        dmrg_curve,
        marker="o",
        color="#1f77b4",
        label="DMRG",
    )
    for label, (bond_dims, errors, color) in model_curves:
        ax.plot(bond_dims, -errors, marker="o", color=color, label=label)
    ax.set_xlabel("Bond dimension (M)")
    ax.set_ylabel(r"$E - E_{hb}$ (mHa)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def plot_truncation_panel(ax, models):
    for idx, (label, df) in enumerate(models.items()):
        color = PALETTE[idx % len(PALETTE)]
        ax.scatter(
            df["truncation_error"] * 1e4,
            -df["ml_error_mHa"],
            label=label,
            s=35,
            alpha=0.6,
            color=color,
        )
    ax.set_xlabel(r"Truncation error $\times 10^4$")
    ax.set_ylabel(r"$E_{\mathrm{ML}} - E_{hb}$ (mHa)")
    ax.set_title("ML error vs truncation error")
    ax.grid(True, alpha=0.3)


def plot_st_gap(ax, models):
    for idx, (model_label, df) in enumerate(models.items()):
        color = PALETTE[idx % len(PALETTE)]
        for label, (singlet_key, triplet_key, ref_gap) in STATE_GROUPS.items():
            singlet = df[df["system"] == singlet_key]
            triplet = df[df["system"] == triplet_key]
            merged = pd.merge(
                singlet,
                triplet,
                on="low_bond_dim",
                suffixes=("_s", "_t"),
            ).sort_values("low_bond_dim")
            if merged.empty:
                continue
            gap_ml = (
                merged["ml_corrected_energy_t"] - merged["ml_corrected_energy_s"]
            ) * 1000
            ax.plot(
                merged["low_bond_dim"],
                gap_ml,
                marker="o",
                color=color,
                label=f"{label} {model_label}",
            )
    for _, (_, _, ref_gap) in STATE_GROUPS.items():
        ax.axhline(ref_gap * 1000, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel("Bond dimension (M)")
    ax.set_ylabel("S-T gap (mHa)")
    ax.set_title("Singlet-triplet gaps")
    ax.grid(True, alpha=0.3)


def main():
    parser = argparse.ArgumentParser(
        description="Create comparison figure for one or more ML models"
    )
    parser.add_argument(
        "--primary",
        default="analysis/reporting/ml_predictions.csv",
        help="CSV for the first model (used if --model is not provided)",
    )
    parser.add_argument(
        "--secondary",
        default="analysis/reporting/ml_predictions_simple.csv",
        help="CSV for the second model (used if --model is not provided)",
    )
    parser.add_argument(
        "--primary-label",
        default="Advanced MPGNN",
        help="Label for the primary model",
    )
    parser.add_argument(
        "--secondary-label",
        default="Simple MPGNN",
        help="Label for the secondary model",
    )
    parser.add_argument(
        "--model",
        action="append",
        metavar="LABEL=CSV",
        help="Add an additional model in the form 'Label=path/to/csv'. Repeatable.",
    )
    parser.add_argument(
        "--output",
        default="analysis/reporting/paper_style_figure_comparison.png",
        help="Path to save the comparison figure",
    )
    args = parser.parse_args()

    model_specs = []
    if args.model:
        model_specs = args.model
    else:
        model_specs = [
            f"{args.primary_label}={args.primary}",
            f"{args.secondary_label}={args.secondary}",
        ]

    models = OrderedDict()
    for spec in model_specs:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --model entry '{spec}'. Expected format 'Label=path/to.csv'."
            )
        label, path = spec.split("=", 1)
        label = label.strip()
        csv_path = path.strip()
        if not label:
            raise ValueError("Model label cannot be empty.")
        models[label] = pd.read_csv(csv_path)

    dmrg_reference = next(iter(models.values()))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for idx, (system_key, title) in enumerate(SYSTEM_MAP.items()):
        ax = axes[idx]
        dmrg_subset = dmrg_reference[dmrg_reference["system"] == system_key]
        model_curves = []
        for model_idx, (label, df) in enumerate(models.items()):
            subset = df[df["system"] == system_key].sort_values("low_bond_dim")
            if subset.empty:
                continue
            model_curves.append(
                (
                    f"{label}",
                    (subset["low_bond_dim"], subset["ml_error_mHa"], PALETTE[model_idx % len(PALETTE)]),
                )
            )
        plot_error_curves(
            ax,
            dmrg_subset,
            [
                (lbl, (dims, errors, color))
                for lbl, (dims, errors, color) in model_curves
            ],
            title,
        )
        if idx == 0:
            ax.legend(fontsize=9)

    plot_truncation_panel(axes[4], models)
    axes[4].legend(fontsize=8)

    plot_st_gap(axes[5], models)
    axes[5].legend(fontsize=8, ncol=2)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()

