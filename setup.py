from setuptools import setup, find_packages

setup(
    name="qc_dmrg_pred",
    version="0.1.0",
    description="Quantum Chemistry Delta-ML Framework for DMRG Energy Predictions",
    author="Ryan Mathieu",
    packages=find_packages(),
    install_requires=[
        "torch",
        "torch_geometric",
        "numpy",
        "matplotlib",
        "pandas",
        "scipy",
        "tqdm",
    ],
    python_requires=">=3.7",
) 