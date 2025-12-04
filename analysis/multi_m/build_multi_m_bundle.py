#!/usr/bin/env python
"""
Utility to assemble a small multi-M dataset bundle for future scaling-law models.

It scans the provided DMRG directories, groups files by system, parses the
energies/TREs, and writes a JSON summary that records every available bond
dimension for the selected systems.
"""

import argparse
import json
import math
import os
import sys
from collections import OrderedDict, defaultdict

CURRENT_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.processors.improved_dmrg_processor import ImprovedDMRGProcessor


DEFAULT_SYSTEMS = [
    "1.C22H12_triangulene_s0",
    "1.C22H12_triangulene_t1",
    "2.C32H14_ovalene",
    "3.C40H20",
    "4.C44H18_peripentacene_s1",
    "4.C44H18_peripentacene_t1",
    "5.C26N7H11",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Assemble a multi-M dataset bundle.")
    parser.add_argument(
        "--data-dirs",
        nargs="+",
        default=["train", "test"],
        help="Directories to scan for DMRG outputs.",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=DEFAULT_SYSTEMS,
        help="Explicit list of system names to include. Defaults to key paper systems.",
    )
    parser.add_argument(
        "--max-systems",
        type=int,
        default=None,
        help="Optional cap on number of systems to include.",
    )
    parser.add_argument(
        "--output",
        default="analysis/multi_m/multi_m_bundle.json",
        help="Path for the generated JSON bundle.",
    )
    parser.add_argument(
        "--mi-threshold",
        type=float,
        default=0.004,
        help="Mutual information threshold for ImprovedDMRGProcessor.",
    )
    return parser.parse_args()


def discover_files(data_dirs, allowed_systems):
    system_paths = defaultdict(list)
    for base_dir in data_dirs:
        if not os.path.isdir(base_dir):
            continue
        for root, _, files in os.walk(base_dir):
            dmrg_files = [f for f in files if f.endswith("_m")]
            if not dmrg_files:
                continue
            system_name = os.path.basename(root)
            if allowed_systems and system_name not in allowed_systems:
                continue
            for file_name in dmrg_files:
                full_path = os.path.join(root, file_name)
                system_paths[system_name].append(
                    {"path": full_path, "source_dir": base_dir}
                )
    return system_paths


def build_system_entry(system_name, file_infos, mi_threshold):
    parsed_entries = []
    for info in file_infos:
        try:
            processor = ImprovedDMRGProcessor(info["path"], mi_threshold=mi_threshold)
        except Exception as exc:
            print(f"[WARN] Skipping {info['path']}: {exc}")
            continue
        entry = {
            "bond_dim": processor.bond_dim,
            "file": info["path"],
            "source_dir": info["source_dir"],
            "truncation_error": processor.truncation_error,
            "log_truncation_error": math.log10(
                max(processor.truncation_error, 1e-15)
            ),
            "dmrg_energy": processor.dmrg_energy,
            "hf_energy": processor.hf_energy,
            "correlation_energy": processor.correlation_energy,
        }
        parsed_entries.append(entry)

    if not parsed_entries:
        return None

    parsed_entries = sorted(parsed_entries, key=lambda e: e["bond_dim"])
    reference = parsed_entries[-1]
    ref_energy = reference["dmrg_energy"]
    for entry in parsed_entries:
        entry["delta_to_ref_mHa"] = (entry["dmrg_energy"] - ref_energy) * 1000.0

    system_entry = {
        "system": system_name,
        "num_entries": len(parsed_entries),
        "reference_bond_dim": reference["bond_dim"],
        "reference_energy": ref_energy,
        "entries": parsed_entries,
    }
    return system_entry


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    system_files = discover_files(args.data_dirs, set(args.systems or []))
    if args.max_systems is not None:
        limited_systems = list(system_files.keys())[: args.max_systems]
    else:
        limited_systems = list(system_files.keys())

    bundle = OrderedDict()
    bundle["source_dirs"] = args.data_dirs
    bundle["num_systems"] = 0
    bundle["systems"] = []

    for system_name in limited_systems:
        entry = build_system_entry(
            system_name, system_files[system_name], mi_threshold=args.mi_threshold
        )
        if entry is None:
            continue
        bundle["systems"].append(entry)
        bundle["num_systems"] += 1

    with open(args.output, "w") as f:
        json.dump(bundle, f, indent=2)

    print(f"Wrote multi-M bundle with {bundle['num_systems']} systems to {args.output}")


if __name__ == "__main__":
    main()

