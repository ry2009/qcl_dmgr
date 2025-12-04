import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

SYSTEM_MAP = {
    "1.C22H12_triangulene_s0": "I (singlet)",
    "2.C32H14_ovalene": "II",
    "3.C40H20": "III",
    "5.C26N7H11": "V",
}

STATE_GROUPS = {
    "I": ("1.C22H12_triangulene_s0", "1.C22H12_triangulene_t1", -0.02375),
    "IV": ("4.C44H18_peripentacene_s1", "4.C44H18_peripentacene_t1", 0.00478),
}


def plot_error_curves(ax, df, system_key, title):
    subset = df[df["system"] == system_key].sort_values("low_bond_dim")
    ax.plot(
        subset["low_bond_dim"],
        subset["dmrg_error_mHa"],
        marker="o",
        label="DMRG",
        color="#1f77b4",
    )
    ax.plot(
        subset["low_bond_dim"],
        subset["ml_error_mHa"],
        marker="o",
        label="DMRG+ML",
        color="#ff7f0e",
    )
    ax.set_xlabel("Bond dimension (M)")
    ax.set_ylabel(r"$E_{hb} - E$ (mHa)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def plot_truncation_panel(ax, df):
    for system_key, label in SYSTEM_MAP.items():
        subset = df[df["system"] == system_key]
        ax.scatter(
            subset["truncation_error"] * 1e4,
            subset["ml_error_mHa"],
            label=label,
            s=60,
        )
    ax.set_xlabel(r"Truncation error $\times 10^4$")
    ax.set_ylabel(r"$E_{hb} - E_{\mathrm{ML}}$ (mHa)")
    ax.set_title("ML error vs truncation error")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


def plot_st_gap(ax, df, singlet_key, triplet_key, reference_gap, label):
    singlet = df[df["system"] == singlet_key]
    triplet = df[df["system"] == triplet_key]
    merged = pd.merge(
        singlet,
        triplet,
        on="low_bond_dim",
        suffixes=("_s", "_t"),
    )
    merged.sort_values("low_bond_dim", inplace=True)

    gap_dmrg = (merged["low_dmrg_energy_t"] - merged["low_dmrg_energy_s"]) * 1000
    gap_ml = (
        merged["ml_corrected_energy_t"] - merged["ml_corrected_energy_s"]
    ) * 1000

    ax.plot(
        merged["low_bond_dim"],
        gap_dmrg,
        marker="o",
        label=f"{label} DMRG",
        color="#1f77b4",
    )
    ax.plot(
        merged["low_bond_dim"],
        gap_ml,
        marker="o",
        label=f"{label} DMRG+ML",
        color="#ff7f0e",
    )
    ax.axhline(reference_gap * 1000, color="k", linestyle="--")


def main():
    parser = argparse.ArgumentParser(description="Paper-style plotting utility")
    parser.add_argument(
        "--predictions",
        default="analysis/reporting/ml_predictions.csv",
        help="CSV with ML predictions",
    )
    parser.add_argument(
        "--output",
        default="analysis/reporting/paper_style_figure.png",
        help="Destination for combined figure",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for ax, (system_key, title) in zip(axes[:4], SYSTEM_MAP.items()):
        plot_error_curves(ax, df, system_key, title)
        if ax == axes[0]:
            ax.legend()

    plot_truncation_panel(axes[4], df)

    ax_gap = axes[5]
    for label, (singlet_key, triplet_key, ref_gap) in STATE_GROUPS.items():
        plot_st_gap(
            ax_gap,
            df,
            singlet_key=singlet_key,
            triplet_key=triplet_key,
            reference_gap=ref_gap,
            label=label,
        )

    ax_gap.set_xlabel("Bond dimension (M)")
    ax_gap.set_ylabel("S-T gap (mHa)")
    ax_gap.set_title("Singlet-triplet gaps")
    ax_gap.grid(True, alpha=0.3)
    ax_gap.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()

