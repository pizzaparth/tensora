"""Datasets and loading."""

from tensora.data.digits import mnist
from tensora.data.loading import DataLoader, Dataset, TensorDataset
from tensora.data.synthetic import spirals, xor

__all__ = ["DataLoader", "Dataset", "TensorDataset", "mnist", "spirals", "xor"]
